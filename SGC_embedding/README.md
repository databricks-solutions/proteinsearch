# Embedding proteins with Serverless GPU compute
 - You'll need to run the data download and ingest scripts first
 - the 3 notebooks in this direct replace notebook 03 (or 03a) in the main directory
 - What we do is:
   - Save Delta table into a Streaming dataset on disk in Volumes
   - Use this to effiently stream data to GPU workers on SGC on notebook 02, wihch saves the output into parquet in volumes
     - note at this stage we have to be very careful with CUDA streams and thread locking to get optimal thoughput
   - Then we pull the parquet we save into a dataframe to write to Delta
   - we don't do the final save to Delta directly here and you might want to edit the model choice etc