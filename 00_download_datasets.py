# Databricks notebook source
# MAGIC %md
# MAGIC # Download Required Datasets
# MAGIC
# MAGIC  - The config file allows you to set which catalog, schema we will use to download data into, and create tables, models etc in
# MAGIC  - The config also allows you to choose which of two datasets (or both) to download, process and embed
# MAGIC  - we use two datasets:
# MAGIC    - **PDB100:** a dataset derived from the Protein Data Bank (PDB), containing protein sequences from the SEQRES records. It is reasonably small (approx **1 million** sequences), focusing on high-quality, experimentally determined structures, useful for detailed structural analysis.
# MAGIC    - **UniRef50:** a clustered set of sequences from the UniProt Knowledgebase, clustered at 50% sequence identity to reduce redundancy while maintaining diversity. This dataset is larger (approx **70 million** sequences) and more diverse than PDB100, useful for broader protein sequence analysis

# COMMAND ----------

import yaml
import os

with open('config.yaml', 'r') as file:
    config_dict = yaml.safe_load(file)

CATALOG = config_dict['unity_catalog']['catalog']
SCHEMA = config_dict['unity_catalog']['schema']
DATA_VOLUME = config_dict['unity_catalog']['data_volume']

spark.sql("CREATE CATALOG IF NOT EXISTS {}".format(CATALOG))
spark.sql("CREATE SCHEMA IF NOT EXISTS {}.{}".format(CATALOG, SCHEMA))
spark.sql("CREATE VOLUME IF NOT EXISTS {}.{}.{}".format(CATALOG, SCHEMA, DATA_VOLUME))

do_pdb100 = '1' if config_dict['steps_included']['ingest_pdb100'] else '0'
do_ur50 = '1' if config_dict['steps_included']['ingest_ur50'] else '0'

os.environ['DO_PDB100'] = do_pdb100
os.environ['DO_UR50'] = do_ur50

os.environ['CATALOG'] = CATALOG
os.environ['SCHEMA'] = SCHEMA
os.environ['DATA_VOLUME'] = DATA_VOLUME

# COMMAND ----------

# MAGIC %sh
# MAGIC
# MAGIC mkdir -p /tmp/downloads/pdb_seqres
# MAGIC
# MAGIC if [ "$DO_PDB100" = "1" ]; then
# MAGIC       echo "Downloading pdb_seqres"
# MAGIC       wget -O /tmp/downloads/pdb_seqres/pdb_seqres.txt https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt
# MAGIC       cp -r /tmp/downloads/pdb_seqres /Volumes/${CATALOG}/${SCHEMA}/${DATA_VOLUME}
# MAGIC fi

# COMMAND ----------

# MAGIC %md
# MAGIC This will take around 15 mins

# COMMAND ----------

# MAGIC %sh
# MAGIC
# MAGIC mkdir -p /tmp/downloads/uniref50
# MAGIC
# MAGIC if [ "$DO_UR50" = "1" ]; then
# MAGIC  
# MAGIC   DOWNLOAD_DIR="/tmp/downloads"
# MAGIC   ROOT_DIR="${DOWNLOAD_DIR}/uniref50"
# MAGIC   SOURCE_URL="https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz"
# MAGIC   BASENAME=$(basename "${SOURCE_URL}")
# MAGIC
# MAGIC   wget -O ${ROOT_DIR}/${BASENAME} ${SOURCE_URL}
# MAGIC   gunzip "${ROOT_DIR}/${BASENAME}"
# MAGIC   
# MAGIC   cp -r ${ROOT_DIR} /Volumes/${CATALOG}/${SCHEMA}/${DATA_VOLUME}
# MAGIC fi

# COMMAND ----------

# MAGIC %md
# MAGIC ### Let's see how many proteins in each dataset
# MAGIC  - in PDB100: about 1 million
# MAGIC  - in UR50: about 70 million
# MAGIC    - proteins run over multiple text lines in this dataset

# COMMAND ----------

# MAGIC %sh
# MAGIC # about 1million sequences (note: divided by 2, fasta)
# MAGIC wc -l  /Volumes/${CATALOG}/${SCHEMA}/${DATA_VOLUME}/pdb_seqres/pdb_seqres.txt

# COMMAND ----------

# MAGIC %sh
# MAGIC head -25  /Volumes/${CATALOG}/${SCHEMA}/${DATA_VOLUME}/uniref50/uniref50.fasta

# COMMAND ----------

# MAGIC %sh
# MAGIC # about 435 million lines in the file - since sequences span rows further processing required to count true entries
# MAGIC wc -l  /Volumes/${CATALOG}/${SCHEMA}/${DATA_VOLUME}/uniref50/uniref50.fasta

# COMMAND ----------

# MAGIC %sh
# MAGIC # Count the number of sequences in the FASTA file by counting lines that start with '>'
# MAGIC grep -c '^>' /Volumes/${CATALOG}/${SCHEMA}/${DATA_VOLUME}/uniref50/uniref50.fasta

# COMMAND ----------

# MAGIC %sh
# MAGIC # get file size in Gb
# MAGIC du -sh /Volumes/${CATALOG}/${SCHEMA}/${DATA_VOLUME}/uniref50/uniref50.fasta | awk '{print $1}'

# COMMAND ----------

# MAGIC %md
# MAGIC ## Add a binary for JackHMMer which we'll use in the app to align sequence sets

# COMMAND ----------

BINARY_VOLUME = 'binaries'
spark.sql("CREATE VOLUME IF NOT EXISTS {}.{}.{}".format(CATALOG, SCHEMA, BINARY_VOLUME))
os.environ['BINARY_VOLUME'] = BINARY_VOLUME

# COMMAND ----------

# MAGIC %sh
# MAGIC sudo apt-get update
# MAGIC sudo apt-get install -yq hmmer
# MAGIC cp /usr/bin/jackhmmer /Volumes/${CATALOG}/${SCHEMA}/${BINARY_VOLUME}/

# COMMAND ----------


