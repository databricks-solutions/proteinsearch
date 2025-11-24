# Databricks notebook source
# MAGIC %md
# MAGIC ### Create an app for protein folding
# MAGIC  - the source code for the app is in the /src directory here.
# MAGIC  - the app needs permissions to run the alphafold workflow and esmfold serving endpoint
# MAGIC    - If you did not setup the ESMfold serving endpoint or alphafold job, parts of the app will not work
# MAGIC  - We use the python SDK to start up the app compute using the pre-made app code placed in src here

# COMMAND ----------

# %pip install --upgrade databricks-sdk
# dbutils.library.restartPython()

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

import shutil
import os
from databricks.sdk.service.apps import (
    App, 
    AppsAPI, 
    AppResource, 
    AppResourceServingEndpoint,
    AppResourceServingEndpointServingEndpointPermission,
    AppDeployment,
    AppDeploymentArtifacts
)
from databricks.sdk import WorkspaceClient
w = WorkspaceClient()

# COMMAND ----------

# make a resource that will allow the app to access the esmfold serving endpoint
esm_resource = AppResource(
    name = 'esm-serving-endpoint',
    serving_endpoint=AppResourceServingEndpoint(
        name = model,
        permission = AppResourceServingEndpointServingEndpointPermission['CAN_QUERY']
    )
)

notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
src_dir = '/Workspace'+'/'.join(notebook_path.split('/')[:-1])+'/app/src'

print(src_dir)

# create the app object
my_app = App(
    name = 'psearch',
    default_source_code_path=src_dir,
    description = "protein search app",
    resources = [
        esm_resource,
    ],
)

# COMMAND ----------

# make a new app.yaml file in src_dir
# it will contain the base_yaml
# but also add new variables for CATALOG, SCHEMA, ENDPOINT_NAME


base_yaml = f"""
command: [
  "python",
  "app.py"
]

env:
  - name: "ESM_SERVING_ENDPOINT"
    valueFrom: "esm-serving-endpoint"
  - name: "CATALOG"
    value: "{CATALOG}"
  - name: "SCHEMA"
    value: "{SCHEMA}"
  - name: "ENDPOINT_NAME"
    value: "{ENDPOINT_NAME}"
  - name: "INDEX_NAMES"
    value: "{'__'.join(index_names.keys())}\""""
for k,v in index_names.items(): 
    base_yaml += f"""
  - name: "{k}"
    value: "{CATALOG}.{SCHEMA}.{v}\""""

app_yaml_path = os.path.join(src_dir, "app.yaml")
if os.path.exists(app_yaml_path):
    os.remove(app_yaml_path)
with open(app_yaml_path, "w") as f:
    f.write(base_yaml)

# COMMAND ----------

try:
    w.apps.create_and_wait(app=my_app)
except Exception as e:
    print(f"Exception occurred while creating the app: {e}")
    if 'An app with the same name already exists.' in f"{e}":
        print("App already exists, we'll just redeploy the code, but if you want to remake the app entirely, you cna delete and recreate")

deployment = w.apps.deploy_and_wait(
    app_name=my_app.name,
    app_deployment=AppDeployment(
        source_code_path=src_dir, 
    )
)

# COMMAND ----------

a = w.apps.get(name=my_app.name)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Ensure permissions are given to the Service Principal on our indices

# COMMAND ----------

# assign read permissions for VS
spark.sql(f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `{a.service_principal_client_id}`")
spark.sql(f"GRANT USE SCHEMA ON SCHEMA {CATALOG}.{SCHEMA} TO `{a.service_principal_client_id}`")
for idx_name in index_names.values(): 
    spark.sql(f"GRANT SELECT ON {CATALOG}.{SCHEMA}.{idx_name} TO `{a.service_principal_client_id}`")

# to read the binary file for jackhmmer
spark.sql(f"GRANT READ VOLUME ON VOLUME {CATALOG}.{SCHEMA}.binaries TO `{a.service_principal_client_id}`")
