# Databricks notebook source
# MAGIC %md
# MAGIC # Embed our datasets
# MAGIC  - We will use ai_query function to do this, this uses the model serving endpoint for ESM2 model.
# MAGIC  - If using larger datasets (ie not subsampling uniref for instance) you may want to upgrade the compute on the model serving endpoint to a larger number of T4 GPUs or A10s/A100s.
# MAGIC     - For increased throughput you can develop more complex code to handle this
# MAGIC     - we provide two other examples of this in this repo:
# MAGIC       - "03a_embed..." notebook :  Orchestrate with park using pandasUDF with GPU instance type classic compute with multiple GPUs
# MAGIC       - "SCG_embedding" directory : contains notebooks and instructions for using serverless GPU compute (SGC, beta release) and StreamingDatasets on Databricks which allows for very custom but very weel controlled CUDA streams and more complex logic. For datasets in excess of 10M seequences it might be prefererable to use this option.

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

if do_pdb100:

    i=model_idx_pdb100

    model_name = f"{models[i].replace('/','__')}"
    model_size = models[i].split('/')[1].split('_')[2]

    uc_table_name = f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['pdb100_table_silver']}"
    out_table_name = f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['pdb100_table_silver']}_{model_size}"

    print(f"""
        CREATE OR REPLACE TABLE {out_table_name} AS
        SELECT *, ai_query(
            endpoint => '{model_name}',
            request => named_struct(
            'inputs', protein_cleaned
            ),
            returnType => 'ARRAY<FLOAT>'
        ) AS embedding
        FROM {uc_table_name}
    """)

    spark.sql(f"""
        CREATE OR REPLACE TABLE {out_table_name} AS
        SELECT *, ai_query(
            endpoint => '{model_name}',
            request => named_struct(
            'inputs', protein_cleaned
            ),
            returnType => 'ARRAY<FLOAT>'
        ) AS embedding
        FROM {uc_table_name}
    """)
    spark.sql(f"""
        ALTER TABLE {out_table_name}
        SET TBLPROPERTIES (delta.enableChangeDataFeed = true)
    """)

# COMMAND ----------

# You might need to set this to something larger than the 150minute default for large datasets - you could set it to something very large if you know its expected and that you intend to check on it
# spark.conf.set('spark.databricks.execution.timeout', timeout_in_seconds)


# COMMAND ----------

spark.conf.set('spark.databricks.execution.timeout', 60*60*3) # 3 hours

# COMMAND ----------

if do_ur50:

    i=model_idx_ur50

    model_name = f"{models[i].replace('/','__')}"
    model_size = models[i].split('/')[1].split('_')[2]

    uc_table_name = f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['ur50_table_silver']}"
    out_table_name = f"{CATALOG}.{SCHEMA}.{config_dict['unity_catalog']['ur50_table_silver']}_{model_size}"

    spark.sql(f"""
        CREATE OR REPLACE TABLE {out_table_name} AS
        SELECT *, ai_query(
            endpoint => '{model_name}',
            request => named_struct(
            'inputs', protein_cleaned
            ),
            returnType => 'ARRAY<FLOAT>'
        ) AS embedding
        FROM {uc_table_name}
    """)
    spark.sql(f"""
        ALTER TABLE {out_table_name}
        SET TBLPROPERTIES (delta.enableChangeDataFeed = true)
    """)
