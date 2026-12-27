# Databricks notebook source
# MAGIC %pip install databricks-vectorsearch
# MAGIC %restart_python

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient
import requests
import time

# COMMAND ----------

import yaml
with open('config.yaml', 'r') as file:
    config_dict = yaml.safe_load(file)
CATALOG = config_dict['unity_catalog']['catalog']
SCHEMA = config_dict['unity_catalog']['schema']

do_pdb100 = '1' if config_dict['steps_included']['ingest_pdb100'] else '0'
do_ur50 = '1' if config_dict['steps_included']['ingest_ur50'] else '0'

models = config_dict['embed_defaults']['models']

ENDPOINT_NAME = config_dict['embed_defaults']['endpoint_name']

workspace_url = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiUrl().get()
access_token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()

# COMMAND ----------

embedding_sizes = {
    '8m': 320,
    '35m': 320,
    '150m': 640
}

# COMMAND ----------

from databricks.sdk import WorkspaceClient
w = WorkspaceClient()
def get_latest_version(model_name):
    versions = w.model_versions.list(model_name)
    latest_version = max(versions, key=lambda v: v.version).version
    return str(latest_version)

# COMMAND ----------

def make_endpoint(endpoint_name, ep_type="STORAGE_OPTIMIZED"):
    client = VectorSearchClient()
    try:
        client.create_endpoint_and_wait(
            name=endpoint_name,
            endpoint_type=ep_type
        )
    except Exception as e:
        if 'ALREADY_EXISTS' in e.__str__():
            print("skipping endpoint creation - already exists")
            pass
        else:
            raise RuntimeError(f"unknown error from client : {e}")
    return True


def create_index(endpoint_name, table, dim):
    client = VectorSearchClient()
    index_name = table+'_index'

    # create_delta_sync_nad_wait() also available
    index = client.create_delta_sync_index(
        endpoint_name=endpoint_name,
        source_table_name=f"{CATALOG}.{SCHEMA}.{table}",
        index_name=f"{CATALOG}.{SCHEMA}.{index_name}",
        pipeline_type="TRIGGERED",
        primary_key="fasta_key",
        embedding_dimension=dim,
        embedding_vector_column="embedding"
    )

# COMMAND ----------

model_idx = config_dict['embed_defaults']['build_pdb100_index_on']
model_size_pdb100 = models[model_idx].split('/')[1].split('_')[2]

model_idx = config_dict['embed_defaults']['build_ur50_index_on']
model_size_ur50 = models[model_idx].split('/')[1].split('_')[2]

model_sizes = {
    'pdb100': model_size_pdb100,
    'ur50': model_size_ur50
}

# COMMAND ----------

# MAGIC %md
# MAGIC NOTE - let's build on same endpoint for now

# COMMAND ----------

if do_pdb100:
    DATASET = 'pdb100'

    endpoint_name = ENDPOINT_NAME
    table = f"{config_dict['unity_catalog'][DATASET+'_table_silver']}_{model_sizes['pdb100']}"

    make_endpoint(endpoint_name)
    create_index(endpoint_name, table, embedding_sizes[model_sizes['pdb100'].lower()])

# COMMAND ----------

if do_ur50:
    DATASET = 'ur50'
    
    endpoint_name = ENDPOINT_NAME
    table = f"{config_dict['unity_catalog'][DATASET+'_table_silver']}_{model_sizes['ur50']}"

    make_endpoint(endpoint_name)
    create_index(endpoint_name, table, embedding_sizes[model_sizes['ur50'].lower()])

# COMMAND ----------


