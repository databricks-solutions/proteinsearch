# Databricks notebook source
# MAGIC %pip install databricks-vectorsearch
# MAGIC %pip install databricks-sdk
# MAGIC %restart_python

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient, VectorSearchIndex
from databricks.sdk import WorkspaceClient
import pandas as pd
import mlflow
from typing import List, Optional, Callable
import numpy as np

# COMMAND ----------

import yaml
with open('config.yaml', 'r') as file:
    config_dict = yaml.safe_load(file)
CATALOG = config_dict['unity_catalog']['catalog']
SCHEMA = config_dict['unity_catalog']['schema']
ENDPOINT_NAME = config_dict['embed_defaults']['endpoint_name']

models = config_dict['embed_defaults']['models']
index_names = {}
for ds in ["pdb100","ur50"]:
    model_idx = config_dict['embed_defaults'][f'build_{ds}_index_on']
    model = models[model_idx].replace('/','__')
    model_size = models[model_idx].split('/')[1].split('_')[2]
    index_names[ds] = f"{config_dict['unity_catalog'][ds+'_table_silver']}_{model_size}_index"

# COMMAND ----------

w = WorkspaceClient()

@mlflow.trace(span_type='RETRIEVER')
def query_vs(
    idx: VectorSearchIndex, 
    embedding_model: Callable,
    sequence : str, 
    columns_retrieve: List[str],
    num_results: Optional[int] = 10,
    l2_distance_threshold: Optional[float] = 2.5
    ):
    q_vector = embedding_model(sequence)
    result = idx.similarity_search(
        query_vector=q_vector,
        num_results=num_results,
        columns=columns_retrieve,
        # score_threshold=(1.0/(1.0+l2_distance_threshold)),
    )
    return result

@mlflow.trace(span_type='LLM')
def query_esm(sequence):
    vector = np.array(w.serving_endpoints.query(
        name=model,
        inputs=[sequence]
    ).predictions)[0,:].tolist()
    return vector

# COMMAND ----------

client = VectorSearchClient()

idxs = {}
for ds in ["pdb100","ur50"]:
    idxs[ds] = client.get_index(
        endpoint_name=ENDPOINT_NAME,
        index_name=f"{CATALOG}.{SCHEMA}.{index_names[ds]}",
    )

# COMMAND ----------

# MAGIC %md
# MAGIC #### Search over the PDB dataset

# COMMAND ----------

result = query_vs(
    idx = idxs['pdb100'], 
    embedding_model = query_esm,
    # thrombin sub-sequence
    sequence = "SMLEKIYIHPRYNWRENLDRDIALMKLKKPVAFSDYIHPVCLPDRETAASLLQAGYKGRVTGWGNLKETWTANVGKGQPSVLQVVNLPIVERPVCKDSTRIRITDNMFCAGYKPDEGKRGDACEGDSG", 
    columns_retrieve = [
        'fasta_key',
        'protein_name',
        'protein_cleaned',
        'protein_length',
    ],
    num_results=5,
    l2_distance_threshold = 2.5
)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Now do over the UR50 index

# COMMAND ----------

result = query_vs(
    idx = idxs['ur50'], 
    embedding_model = query_esm,
    # thrombin sub-sequence
    sequence = "SMLEKIYIHPRYNWRENLDRDIALMKLKKPVAFSDYIHPVCLPDRETAASLLQAGYKGRVTGWGNLKETWTANVGKGQPSVLQVVNLPIVERPVCKDSTRIRITDNMFCAGYKPDEGKRGDACEGDSG", 
    columns_retrieve = [
        'fasta_key',
        'protein_name',
        'protein_cleaned',
    ],
    num_results=5,
    l2_distance_threshold = 2.5
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## We can also time the UR50 search
# MAGIC  - timings do appear in the trace, but of course we can profile with python time library over repeats too
# MAGIC  - timings here reflect 5% of UR50 being indexed, which is about 3.5M proteins
# MAGIC  - latency scales very well for vector search with latency scaling from 300ms for 1M embeddings to 500ms for 1Bn embeddings on storage optimized endpoints
# MAGIC    - note our timing here on this 3.5M embedding storage optimized is in line with these estimates 
# MAGIC    - our timing here also includes the call to the ESM model which adds some additional latency yet we still get ~400ms latency with model call + vector search

# COMMAND ----------

import time
import numpy as np

# turn off tracing for benchmarking
mlflow.tracing.disable()

times = []

for i in range(5):
  t0 = time.time()
  result = query_vs(
      idx = idxs['ur50'], 
      embedding_model = query_esm,
      # thrombin sub-sequence
      sequence = "SMLEKIYIHPRYNWRENLDRDIALMKLKKPVAFSDYIHPVCLPDRETAASLLQAGYKGRVTGWGNLKETWTANVGKGQPSVLQVVNLPIVERPVCKDSTRIRITDNMFCAGYKPDEGKRGDACEGDSG", 
      columns_retrieve = [
        'fasta_key',
        'protein_name',
        'protein_cleaned',
      ],
      num_results=5,
      l2_distance_threshold = 2.5
  )
  t_ = time.time()-t0
  times.append(t_)

print('mean execution time = {:.2f} seconds'.format(np.mean(times)))

# COMMAND ----------


