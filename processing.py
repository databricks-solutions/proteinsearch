from pyspark.sql import SparkSession
import pyspark.sql.functions as F
from pyspark.sql.window import Window
from pyspark.sql import types as T
from pyspark.sql import DataFrame
from typing import Optional, Callable

spark = SparkSession.getActiveSession()

def read_fasta_to_df_fast(file_path: str) -> DataFrame:
    """
    Reads a FASTA file and converts it into a DataFrame with protein sequences.
    Able to handle case when sequences run over multiple lines

    Args:
        file_path (str): Path to the FASTA file.

    Returns:
        DataFrame: A DataFrame containing protein sequences and their corresponding FASTA keys.
    """
    df = spark.read.text(file_path)
    fasta_rdd = df.rdd.map(lambda row: row[0])
 
    # fn to handle lines in case sequences can be multi-line (as in uniref datasets) 
    def process_chunk(lines):
        buffer = []
        sequences = []
        fasta_key = None
        for line in lines:
            if line.startswith(">"):
                # If the buffer is not empty, add the previous sequence to the sequences
                if buffer:
                    sequences.append((fasta_key, "".join(buffer)))
                    buffer = []
                # else new key
                fasta_key = line[1:].strip()
            else:
                # Add the sequence line to the buffer
                buffer.append(line)
        # don't forget the final one needs to be cusght
        if buffer:
            sequences.append((fasta_key, "".join(buffer)))
        return sequences

    sequences_rdd = fasta_rdd.mapPartitions(process_chunk)
    sequences_df = spark.createDataFrame(sequences_rdd, ["fasta_key", "protein"])
    return sequences_df

def read_fasta_to_df_safe(file_path: str, base_schema: Optional[str]=None, save_intermediates=False) -> DataFrame:
    """
    Reads a FASTA file and converts it into a DataFrame with protein sequences.
    Able to handle case when sequences run over multiple lines

    Args:
        file_path (str): Path to the FASTA file.
        base_schema (str): Only used if save_intermediates is True. Name of the schema where the intermediate tables will be saved full schema name eg "catalog.schema". 
        save_intermediates (bool, optional): Whether to save intermediate tables. Defaults to False.

    Returns:
        DataFrame: A DataFrame containing protein sequences and their corresponding FASTA keys.
    """
    df = spark.read.text(file_path)

    df_with_flag = df.withColumn("is_id", F.when(F.col("value").startswith(">"), True).otherwise(False))
    df_with_flag = df_with_flag.withColumn("numerical_order", F.monotonically_increasing_id())
    df_with_flag = df_with_flag.repartitionByRange(1000, "numerical_order")

    # write df_with_flag to delta, then read back for further processing
    if save_intermediates:
        df_with_flag.write.format("delta")\
            .mode("overwrite")\
            .option("overwriteSchema", "true")\
            .saveAsTable(f"{base_schema}.fasta_with_flag")

        df_with_flag = spark.table(f"{base_schema}.fasta_with_flag")

    window_spec = Window.orderBy("numerical_order")
    df_with_group = df_with_flag.withColumn("group_id", F.sum(F.col("is_id").cast("int")).over(window_spec))

    if save_intermediates:
        # write to table, optimize and zorder by group_id
        df_with_group.write.format("delta")\
            .mode("overwrite")\
            .option("overwriteSchema", "true")\
            .saveAsTable(f"{base_schema}.fasta_with_group")

        spark.sql(f"OPTIMIZE {base_schema}.fasta_with_group ZORDER BY group_id")
        df_with_group = spark.table(f"{base_schema}.fasta_with_group")
    else:
        df_with_group = df_with_group.repartition(1000, "group_id")

    result_df = df_with_group.filter(df_with_group.is_id == False).groupBy("group_id").agg(
            F.concat_ws("", 
                F.sort_array(
                    F.collect_list(
                        F.struct("numerical_order", "value")
                    )
                ).getField("value")
            ).alias("protein")
        )

    map_df = df_with_group\
        .filter(df_with_group.is_id == True)\
        .select(
            F.col('value').alias('fasta_key'),
            'group_id'
        )

    result_df = result_df.join(
        map_df,
        on='group_id',
        how='left',
    )

    return result_df

def clean_pdb(sdf: DataFrame) -> DataFrame:
    """
    Cleans and processes a DataFrame containing protein data from PDB datasets.

    Args:
        sdf (DataFrame): Input DataFrame with fasta data.

    Returns:
        DataFrame: A cleaned DataFrame with additional columns for PDB ID, chain ID, protein length, and cleaned protein sequence.
    """
    sdf = sdf.withColumn(
        'fasta_infos',
        F.split(F.col('fasta_key'), ' ')
    ).withColumn(
        'fasta_name',
        F.expr("substring(fasta_infos[0], 2, length(fasta_infos[0]) - 1)")
    ).withColumn(
        'PDB_ID',
        F.split(F.col('fasta_name'), '_')[0]
    ).withColumn(
        'PDB_CHAIN_ID',
        F.split(F.col('fasta_name'), '_')[1]
    ).withColumn(
        'protein_length',
        F.trim(F.split(F.col('fasta_infos')[2], ':')[1]).cast('int')
    ).withColumn(
        'protein_name',
        F.concat_ws(" ", F.expr("slice(fasta_infos, 4, size(fasta_infos) - 1)"))
    ).withColumn(
        'protein_cleaned',
        F.regexp_replace("protein", "^X+|X+$", "")
    ).withColumn(
        'protein_cleaned_len',
        F.length('protein_cleaned')
    ).drop(
        'fasta_infos',
        'fasta_name',
        'group_id'
    )
    return sdf

def clean_uniref(sdf: DataFrame) -> DataFrame:
    """
    Cleans and processes a DataFrame containing protein data from Uniref datasets.

    Args:
        sdf (DataFrame): Input DataFrame with fasta data.

    Returns:
        DataFrame: A cleaned DataFrame with additional columns for taxID, tax, repID, n, protein length, and cleaned protein sequence.
    """
    sdf = sdf.withColumn(
        'fasta_infos',
        F.split(F.col('fasta_key'), ' ')
    ).withColumn(
        'fasta_name',
        F.expr("substring(fasta_infos[0], 2, length(fasta_infos[0]) - 1)")
    ).withColumn(
        'protein_name',
        F.expr("slice(fasta_infos, 2, array_position(fasta_infos, filter(fasta_infos, x -> x like 'n=%')[0]) - 2)")
    ).withColumn(
        'taxID',
        F.expr("split(filter(fasta_infos, x -> x like 'TaxID=%')[0], '=')[1]")
    ).withColumn(
        'tax',
        F.expr("split(filter(fasta_infos, x -> x like 'Tax=%')[0], '=')[1]")
    ).withColumn(
        'repID',
        F.expr("split(filter(fasta_infos, x -> x like 'RepID=%')[0], '=')[1]")
    ).withColumn(
        'n',
        F.expr("split(filter(fasta_infos, x -> x like 'n=%')[0], '=')[1]")
    ).withColumn(
        'protein_name',
        F.concat_ws(" ", F.col('protein_name'))
    ).withColumn(
        'protein_cleaned',
        F.regexp_replace("protein", "^X+|X+$", "")
    ).withColumn(
        'protein_cleaned_len',
        F.length('protein_cleaned')
    ).drop(
        'group_id',
        'fasta_infos'
    )
    return sdf

def post_process_clean_df(
    sdf: DataFrame, 
    min_length: Optional[int] = 30, 
    max_length: Optional[int] = None,
    fraction_xu_allowed: Optional[float]=0.2
    ) -> DataFrame:
    """ remove any unwanted poor quality sequences

    Args:
        sdf (DataFrame): Input DataFrame with cleaned fasta data.
        min_length (Optional[int], optional): Minimum length of protein sequence to keep. Defaults to 30.
        fraction_xu_allowed (Optional[float], optional): Fraction of X or U allowed in protein sequence. Defaults to 0.2.

    """
    # remove any sequences that are too short
    sdf = sdf.filter(
        sdf.protein_cleaned_len > min_length
    )
    if max_length is not None:
        sdf = sdf.filter(
            sdf.protein_cleaned_len < max_length
        )

    # if X or U still makes up > fraction of the protein_cleaned string column, remove it
    sdf = sdf.filter(
        (F.length(F.regexp_replace(F.regexp_replace('protein_cleaned', 'X', ''), 'U', '')) / F.length('protein_cleaned')) > (1-fraction_xu_allowed)
    )
    # remove any duplicate sequences
    sdf = sdf.dropDuplicates(['protein_cleaned'])
    return sdf

class DataPipeline():
    def __init__(
        self, 
        cleaning_function: Callable[[DataFrame], DataFrame],
        mode: Optional[str] = "fast",
        min_length: Optional[int] = 30,
        max_length: Optional[int] = None,
        fraction_xu_allowed: Optional[float]=0.2
    ):
        self.mode = mode
        self.cleaning_function = cleaning_function
        self.min_length = min_length
        self.max_length = max_length
        self.fraction_xu_allowed = fraction_xu_allowed

    def _save_table(self,df: DataFrame, table_name: str):
        df.write.format("delta")\
        .mode("overwrite")\
        .option("overwriteSchema", "true")\
        .saveAsTable(table_name)

    def _bronze_process(self, file_path: str, bronze_dest: str):
        if self.mode == "fast":
            sdf = read_fasta_to_df_fast(file_path)
        elif self.mode == 'safe':
            sdf = read_fasta_to_df_safe(file_path)
        else:
            raise ValueError("Invalid mode. Must be 'fast' or 'safe'.")
        self._save_table(sdf, bronze_dest)

    def _silver_process(self, file_path: str, bronze_dest: str, silver_dest: str):
        sdf = spark.table(bronze_dest)
        sdf = self.cleaning_function(sdf)
        sdf = post_process_clean_df(sdf, self.min_length, self.max_length, self.fraction_xu_allowed)
        self._save_table(sdf, silver_dest)

    def __call__(
        self,
        file_path: str,
        bronze_dest: str,
        silver_dest: str,
    ):
        """ run the pipeline
        Args:
            file_path (str): Path to fasta file.
            bronze_dest (str): Destination table name for bronze data.
            silver_dest (str): Destination table name for silver data.
        """
        self._bronze_process(file_path, bronze_dest)
        print("bronze table created")
        self._silver_process(file_path, bronze_dest, silver_dest)
        print("silver table created")
        return None
        






