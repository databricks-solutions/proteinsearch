# Databricks notebook source
# MAGIC %pip install sentence_transformers
# MAGIC %pip install mlflow[databricks]
# MAGIC %restart_python 

# COMMAND ----------

from sentence_transformers import models, SentenceTransformer
import mlflow

# COMMAND ----------

import yaml
with open('config.yaml', 'r') as file:
    config_dict = yaml.safe_load(file)
CATALOG = config_dict['unity_catalog']['catalog']
SCHEMA = config_dict['unity_catalog']['schema']
hf_models = [m for m in config_dict['embed_defaults']['models'] if m.startswith('facebook/esm')]

# COMMAND ----------

def register_model(hf_model_name, uc_model_name):
    transformer = models.Transformer(hf_model_name, max_seq_length=1024)
    pooling = models.Pooling(transformer.get_word_embedding_dimension(), pooling_mode="mean")
    model = SentenceTransformer(modules=[transformer, pooling]) #, normalize])

    data = ["CASSR", "DERPKGGFT"]
    signature = mlflow.models.infer_signature(
        model_input=data,
        model_output=model.encode(data)
    )

    mlflow.sentence_transformers.log_model(
        model=model,
        artifact_path="model",
        task="llm/v1/embeddings",
        registered_model_name=f"{CATALOG}.{SCHEMA}.{uc_model_name}",
        input_example=data,
        pip_requirements=[
            "mlflow==3.6.0",
            "cloudpickle==3.0.0",
            "sentence-transformers==5.1.2",
            "torch",
            "torchvision",
        ],
        signature=signature,
    )

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")
for model in hf_models:
    model_out = model.replace('/','__')
    print(model)
    register_model(model, model_out)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Now we will serve the models we wish to use for building the vector indices
# MAGIC
# MAGIC We need to serve them so that we can hit the model on the fly as needed when doing the vector search.
# MAGIC
# MAGIC For building the vector index itself we can use the models loaded into GPU rather than serving them, though one can also serve them over multiple GPUs and build the embedding table that way too.
# MAGIC
# MAGIC We use GPU_SMALL compute for the endpoint, but this can be altered. Additionally we use scale_to_zero to ensure endpoint turns off when not in use, for production workloads you may wish to disable this.

# COMMAND ----------

do_pdb100 = '1' if config_dict['steps_included']['ingest_pdb100'] else '0'
do_ur50 = '1' if config_dict['steps_included']['ingest_ur50'] else '0'

models = config_dict['embed_defaults']['models']
model_idx_pdb100 = config_dict['embed_defaults']['build_pdb100_index_on']
model_idx_ur50 = config_dict['embed_defaults']['build_ur50_index_on']

models_do = list(set([
    models[model_idx_pdb100].replace('/','__'),
    models[model_idx_ur50].replace('/','__')
]))
print(models_do)

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput, 
    ServedEntityInput,
    ServedModelInputWorkloadType,
    AutoCaptureConfigInput,
    ServingModelWorkloadType
)
from databricks.sdk import errors

w = WorkspaceClient()

def serve_model(base_model_name):

    model_name = f"{CATALOG}.{SCHEMA}.{base_model_name}"
    versions = w.model_versions.list(model_name)
    latest_version = max(versions, key=lambda v: v.version).version
    print("version being served = ", latest_version)

    served_entities=[
        ServedEntityInput(
            entity_name=model_name,
            entity_version=latest_version,
            name=base_model_name,

            workload_type=ServingModelWorkloadType("GPU_SMALL"),
            workload_size="Small",
            scale_to_zero_enabled=True
        )
    ]
    auto_capture_config = AutoCaptureConfigInput(
        catalog_name = CATALOG,
        schema_name=SCHEMA,
        table_name_prefix=f'{base_model_name}_serving',
        enabled=True
    )

    try:
        # try to update the endpoint if already have one
        existing_endpoint = w.serving_endpoints.get(base_model_name)
        # may take some time to actually do the update
        status = w.serving_endpoints.update_config(
            name=base_model_name,
            served_entities=served_entities,
            auto_capture_config=auto_capture_config,
        )
    except errors.platform.ResourceDoesNotExist as e:
        # if no endpoint yet, make it, wait for it to spin up, and put model on endpoint
        status = w.serving_endpoints.create(
            name=base_model_name,
            config=EndpointCoreConfigInput(
                name=base_model_name,
                served_entities=served_entities,
                auto_capture_config = auto_capture_config,
            )
        )

    print(status)

# COMMAND ----------

for base_model_name in models_do:
    serve_model(base_model_name)

# COMMAND ----------


