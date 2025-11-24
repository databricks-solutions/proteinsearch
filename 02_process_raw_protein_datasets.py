# Databricks notebook source
# MAGIC %md
# MAGIC # Read in raw fasta files using distributed read
# MAGIC  - the raw file is read in parallel using distributed compute
# MAGIC  - the metadata in the fasta keys is also processed out to form a nice table with columns for the metadata entries for faster filtering
# MAGIC  - we limit sequences to be within a certain length, but that's optional

# COMMAND ----------

from processing import DataPipeline, clean_pdb, clean_uniref

# COMMAND ----------

pdb_pipeline = DataPipeline(
    clean_pdb,
    max_length=2048, # we are mostly interested in shorter proteins in any case and most are < 2048 also, limit the burden
)

ur_pipeline = DataPipeline(
    clean_uniref,
    max_length=2048, # we are mostly interested in shorter proteins in any case and most are < 2048 also, limit the burden
    mode='safe'
)

# COMMAND ----------

import yaml
with open('config.yaml', 'r') as file:
    config_dict = yaml.safe_load(file)
CATALOG = config_dict['unity_catalog']['catalog']
SCHEMA = config_dict['unity_catalog']['schema']
DATA_VOLUME = config_dict['unity_catalog']['data_volume']

do_pdb100 = '1' if config_dict['steps_included']['ingest_pdb100'] else '0'
do_ur50 = '1' if config_dict['steps_included']['ingest_ur50'] else '0'

# COMMAND ----------

pdb100_path = f"/Volumes/{CATALOG}/{SCHEMA}/{DATA_VOLUME}/pdb_seqres/pdb_seqres.txt"
ur50_path = f"/Volumes/{CATALOG}/{SCHEMA}/{DATA_VOLUME}/uniref50/uniref50.fasta"

# COMMAND ----------

if do_pdb100:
    pdb_pipeline(
        pdb100_path,
        f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['pdb100_table_bronze']}",
        f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['pdb100_table_silver']}",
    )

# COMMAND ----------

print(spark.table(f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['pdb100_table_bronze']}").count())
print(spark.table(f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['pdb100_table_silver']}").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Process the ~70 million UR50 sequences in 
# MAGIC  - fast mode - 7 minutes on 4 4-core machines.
# MAGIC  - safe mode - 16mins (but guarantees no malformed or truncated sequences around partition boundaries when have multi-line FASTA)

# COMMAND ----------

if do_ur50:
    ur_pipeline(
        ur50_path,
        f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['ur50_table_bronze']}",
        f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['ur50_table_silver']}",
    )

# COMMAND ----------

print(spark.table(f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['ur50_table_bronze']}").count())
print(spark.table(f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['ur50_table_silver']}").count())

# COMMAND ----------


