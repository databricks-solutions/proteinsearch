# Databricks notebook source
# MAGIC %md
# MAGIC # Embed Protein sequences and place in Delta Table using PandasUDF
# MAGIC  - requires tuning but can be slightly faster than ai_query
# MAGIC    - For maximal efficiency use Serverless GPU compute (see SGC_embedding directory) but note that is in beta and also requires substantial codebase
# MAGIC  - Use the ESM model (of whatever size) to embed proteins using distributed GPUs over spark
# MAGIC  - We control the batch size so that we optimize throughput on the GPU (ie max GPU memory utilization)
# MAGIC  - We use a pandasUDF to do the batch inference, loading the model once per task only and then iterating batches within that task.
# MAGIC  - By default use the small 8M model, but in our testing 150M gives much better lookup performance (based on BLOSUM62 scoring), and 150M may be a good choice for balancing cost and performance.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import types as T
from typing import Iterator
from delta.tables import DeltaTable

import pandas as pd
import mlflow

# COMMAND ----------

PARTITIONS = 4 # number of GPU machines you're using in your cluster

# COMMAND ----------

import yaml
with open('config.yaml', 'r') as file:
    config_dict = yaml.safe_load(file)
CATALOG = config_dict['unity_catalog']['catalog']
SCHEMA = config_dict['unity_catalog']['schema']

do_pdb100 = '1' if config_dict['steps_included']['ingest_pdb100'] else '0'
do_ur50 = '1' if config_dict['steps_included']['ingest_ur50'] else '0'

models = config_dict['embed_defaults']['models']
batch_sizes = config_dict['embed_defaults']['batch_sizes']

model_idx_pdb100 = config_dict['embed_defaults']['build_pdb100_index_on']
model_idx_ur50 = config_dict['embed_defaults']['build_ur50_index_on']

# COMMAND ----------

from databricks.sdk import WorkspaceClient
w = WorkspaceClient()
def get_latest_version(model_name):
    versions = w.model_versions.list(model_name)
    latest_version = max(versions, key=lambda v: v.version).version
    return str(latest_version)

# COMMAND ----------

def do_merged_embedding(
    sdf, 
    model_name : str, 
    model_version : str, 
    out_table_name : str, 
    batch_size : int, 
    uc_table_name = None,  
    partitions : int = 0,
    overwrite = False
    ):

    spark.conf.set(
        "spark.sql.execution.arrow.maxRecordsPerBatch", 
        batch_size
    )

    @F.pandas_udf(returnType=T.ArrayType(T.FloatType()))
    def perform_embedding(batch_iter: Iterator[pd.Series]) -> Iterator[pd.Series]:
        mlflow.set_registry_uri("databricks-uc")
        loaded_model = mlflow.pyfunc.load_model(f"models:/{model_name}/{model_version}")
        for batch in batch_iter:
            batch_embedding_arr = loaded_model.predict(batch.tolist())
            batch_embedding_sr = pd.Series(list(batch_embedding_arr))
            yield batch_embedding_sr

    # force partioning option - useful for small tables and testing
    if partitions>0:
        sdf = sdf.repartition(partitions)

    sdf = sdf.withColumn(
        'embedding',
        perform_embedding(F.col('protein_cleaned'))
    )
    
    # write table or merge in if a pre-existing table
    if not overwrite:
        delta_table = DeltaTable.forName(spark, uc_table_name)
        delta_table.alias("tgt").merge(
            sdf.select('fasta_key', 'embedding').alias("src"),
            "tgt.fasta_key = src.fasta_key"
        ).whenMatchedUpdateAll().execute()
    else:
        sdf.write\
        .format("delta")\
        .mode("overwrite")\
        .option("overwriteSchema", "true")\
        .saveAsTable(out_table_name)

# COMMAND ----------

if do_pdb100:

    i=model_idx_pdb100

    model_name = f"{CATALOG}.{SCHEMA}.{models[i].replace('/','__')}"
    model_version = get_latest_version(model_name)

    model_size = models[i].split('/')[1].split('_')[2]

    uc_table_name = f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['pdb100_table_silver']}"
    out_table_name = f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['pdb100_table_silver']}_{model_size}"

    sdf = spark.table(uc_table_name)

    do_merged_embedding(
        sdf,
        model_name, 
        model_version, 
        out_table_name,
        batch_size=batch_sizes[i],
        partitions=PARTITIONS,
        overwrite=True
    )

    # required for VS
    spark.sql(f"""
        ALTER TABLE {out_table_name}
        SET TBLPROPERTIES (delta.enableChangeDataFeed = true)
    """)

# COMMAND ----------

# MAGIC %md
# MAGIC # UR50 embedding - notes
# MAGIC UR50 is a much larger dataset and embedding with a model like ESM2 may take a long time due to the attention mechanism, especially on older GPUs like T4s
# MAGIC
# MAGIC For large scale embedding with niche embedding model types we may recommend using torch datasets in the pandasUDF, and using more recent protein embedding models with newer attention mechanisms and newer GPUs with larger memory (also allows for larger batches, as well as more recent architecture enhancements and CUDA versions)

# COMMAND ----------

if do_ur50:
    i = model_idx_ur50

    model_name = f"{CATALOG}.{SCHEMA}.{models[i].replace('/','__')}"
    model_version = get_latest_version(model_name)

    model_size = models[i].split('/')[1].split('_')[2]

    FRACTION = config_dict['steps_included']['sampling_percent_ur50']/100
    print(FRACTION)
    uc_table_name = f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['ur50_table_silver']}"
    out_table_name = f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['ur50_table_silver']}_{model_size}"

    sdf = spark.table(uc_table_name).sample(FRACTION)

    do_merged_embedding(
        sdf,
        model_name, 
        model_version, 
        out_table_name,
        batch_size=batch_sizes[i],
        partitions=PARTITIONS,
        overwrite=True # use False if part of an updating pipeline
    )

    spark.sql(f"""
        ALTER TABLE {out_table_name}
        SET TBLPROPERTIES (delta.enableChangeDataFeed = true)
    """)

# COMMAND ----------


