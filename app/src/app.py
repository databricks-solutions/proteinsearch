import gradio as gr
import logging
from databricks.sdk import WorkspaceClient
import os
from typing import Optional,List,Union,Callable
import requests
import pandas as pd
import numpy as np
import mlflow
from Bio.Align import PairwiseAligner
from Bio.Align import substitution_matrices
# internal imports
from msa import get_jackhmmer_alignment

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize the Databricks Workspace Client
w = WorkspaceClient()

# global vars
CATALOG = os.environ.get('CATALOG')
SCHEMA = os.environ.get('SCHEMA')
ENDPOINT_NAME = os.environ.get('ENDPOINT_NAME')
IDX_NAMES = os.environ.get('INDEX_NAMES').split('__')
JACKHMMER_PATH = '/tmp/binaries/jackhmmer'
BMAT = substitution_matrices.load("BLOSUM62")
BMEAN = np.mean([BMAT[i, i] for i in range(len(BMAT.alphabet))])

# VS indices
idxs = {}
for idx_name in IDX_NAMES:
    idxs[idx_name] = os.environ.get(idx_name)

# --- jackhmmer for msa on hits --------------

# make path to the binary file if not exists
if not os.path.exists(JACKHMMER_PATH):
    os.makedirs(os.path.dirname(JACKHMMER_PATH), exist_ok=True)
    
# download binary from volumes and make available for use as binary
with open(JACKHMMER_PATH, "wb") as file:
    response = w.files.download(
        f'/Volumes/{CATALOG}/{SCHEMA}/binaries/jackhmmer'
    )
    if response.contents._response.status_code==200:
        raw_read = response.contents.read()
        # content = base64.b64decode(raw_read)
    else:
        print(f"got an error, status_code is : {response.contents._response.status_code}")
    file.write(raw_read)

# make exectuable
os.chmod(JACKHMMER_PATH, 0o755)
# ---- end jackhmmer setup ----------------


# ------------------ HELPER FUNCTIONS --------------------------------

def query_vs(
    idx_name: str,
    embedding_model: Callable,
    sequence : str, 
    columns_retrieve: List[str],
    num_results: Optional[int] = 10,
    l2_distance_threshold: Optional[float] = 2.5
    ):
    q_vector = embedding_model(sequence)
    logging.info(f"using the following index: {idx_name}")
    result = w.vector_search_indexes.query_index(
        index_name=idx_name,
        query_vector=q_vector,
        columns=columns_retrieve,
        num_results=5,
    )
    return result

def query_esm(sequence):
    vector = np.array(w.serving_endpoints.query(
        name=os.environ.get('ESM_SERVING_ENDPOINT'),
        inputs=[sequence]
    ).predictions)[0,:].tolist()
    return vector


def query_to_df(input_text: str, dataset:str) -> pd.DataFrame:
    logging.info(f"dataset = {dataset}")
    logging.info(f"the idx is {idxs[dataset]}")
    logging.info(f"idxs are {idxs}")

    result = query_vs(
        idx_name = idxs[dataset], 
        embedding_model = query_esm,
        sequence = input_text,
        columns_retrieve = [
            'fasta_key',
            'protein_name',
            'protein_cleaned',
        ],
        num_results=5,
        l2_distance_threshold = 2.5
    )
    df = pd.DataFrame(
        result.result.data_array,
        columns = [c.name for c in result.manifest.columns]
    ).rename(columns={
        'protein_cleaned':'protein'
    }).sort_values(by='score', ascending=False)
    return df

def get_scores(proteins, input_protein):
    # make the aligner
    aligner = PairwiseAligner()
    aligner.substitution_matrix = BMAT
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -1

    scores = []
    for seq in proteins:
        logging.info(f"protien 1: {input_protein}")
        logging.info(f"protien 2: {seq}")
        score_ = aligner.align(input_protein, seq.upper().replace('-',''))[0].score
        score_ = score_ / (BMEAN * len(seq)) # assumes seq is the same length after JACKHMMER
        scores.append(score_)
    return scores

def get_overlap_and_score(df, original_protein):
    base_keys = df.fasta_key.values
    base_names = df.protein_name.values
    proteins = df.protein.values
    # vs_scores = df.score.values
    input_seq = original_protein

    jk_keys = [b+'//'+n for b,n in zip(base_keys,base_names)]
    a3m = get_jackhmmer_alignment(
        original_protein, 
        sequences= [(k, s) for k,s in zip(jk_keys,proteins)],
        jackhmmer_binary_path=JACKHMMER_PATH
    )

    keys = []
    aligned_seqs = []
    for line in a3m.split("\n"):
        if line.startswith('>'):
            keys.append(line)
        else:
            if line=='':
                break
            aligned_seqs.append(line)
    
    # split on // to seperate out the protein name and in key
    # split on '[' removes some of the additional output to make easier reading
    fasta_keys = ['input']+[k.split('//')[0].split('[')[0] for k in keys[1:]] 
    prot_names = ['input']+[k.split('//')[1] for k in keys[1:]]
    df_out = pd.DataFrame({
        'key': fasta_keys,
        'protein_name': prot_names,
        'aligned_seq': aligned_seqs
    })

    scores = get_scores(aligned_seqs, aligned_seqs[0])
    df_out['norm_BLOSUM62'] = scores 

    df_out = df_out.merge(
        df[['protein_name','score']].rename(columns={'score':'vs_score'}),
        on = 'protein_name',
        how='left'
    ).sort_values(by='norm_BLOSUM62', ascending=False)
    return df_out

# --------------------------------------------------------------------------------------------
# ----- the APP ------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------

with gr.Blocks(title="Protein Sequence Search", theme='shivi/calm_seafoam') as demo_blocks:
    gr.Markdown("## Protein Sequence Search")
    gr.Markdown(
        """
        Enter a protein sequence and select a dataset to search for similar proteins using vector search.
        """
    )
    with gr.Row():
        gr.Markdown(
            """
            **datasets**:
            - PDB100
            - Uniref50 (ur50) (subsampled for demo)
        """)
        gr.Markdown("""
            **modes**:
            - regular
            - aligned
        """)
    with gr.Accordion("modes : details", open=False):
        gr.Markdown("""
         - **regular:** display the vector search hits
           - we include the score from the vector search, and a normalized BLOSUM62 score (normed by length and the mean of the diagonal of the BLOSUM62 matrix) so that scores with same sequence are close to 1.
           - Note that these scores will be correlated, though the level of correlation will be better with larger ESM models. We suggest testing this oneself at larger scale.
        - **aligned**: display the MSA aligned vecot search hits
            - we use JackHMMer with very permissive filters to get aligned (MSA) sequences among the vector search hits.
            - Some sequences from the vector search may be removed if ther are very far from the input sequence
        """)
    with gr.Row():
        input_text = gr.Textbox(label="Input Protein Sequence", lines=2, scale=8)
        dataset = gr.Dropdown(choices=["(select dataset)"] + IDX_NAMES, label="Dataset", scale=1)
        mode = gr.Dropdown(choices=["(select mode)", 'regular', 'aligned'], label="Mode", scale=1)
    output_df = gr.Dataframe(
        headers=["fasta_key", "protein_name", "protein_cleaned"],
        label="Search Results",
        interactive=False,
        wrap=True,
        height=500
    )
    submit_btn = gr.Button("Search", variant="primary")
    gr.Examples(
        examples=[
            ["DVQLQESGGGSVQAGGSLRLSCVASGVTSTRPCIGWFRQAPGKEREGVAVVNFKGDSTYITDSVKGRFTISRDEDSDTVYLQMNSLKPEDTATYYCAADVNRGGFCYIEDWYFSYWGQGTQVTV", IDX_NAMES[0], "regular"],
            ["DVQLQESGGGSVQAGGSLRLSCVASGVTSTRPCIGWFRQAPGKEREGVAVVNFKGDSTYITDSVKGRFTISRDEDSDTVYLQMNSLKPEDTATYYCAADVNRGGFCYIEDWYFSYWGQGTQVTV", IDX_NAMES[0], "aligned"],
            ["DVQLQESGGGSVQAGGSLRLSCVASGVTSTRPCIGWFRQAPGKEREGVAVVNFKGDSTYITDSVKGRFTISRDEDSDTVYLQMNSLKPEDTATYYCAADVNRGGFCYIEDWYFSYWGQGTQVTV", IDX_NAMES[1], "aligned"],
        ],
        inputs=[input_text, dataset, mode],
        label="Example Queries"
    )
    with gr.Accordion("Note on model choice", open=False):
        gr.Markdown("""
        In the demo, by default we use ESM8M for speed, but in practice for higher performance search we would suggest using a larger model. In our testing ESM150M seems to be a good balance.
        """)
    with gr.Accordion("Note on MSA/performance", open=False):
        gr.Markdown("""
        In this simple example we search over whole protein sequences. It's worth noting that if one wants to do sequence search over subsequences (i.e., it's ok if only a reasnable subsequence matches) that a different approach with building indices over subsequences and search over those would need to be implented. This can be performed with a similar solution. Please contect us if you'd like to know more about this.
        """)
    gr.Markdown("We use the gradio theme [`shivi/calm_seafoam`](https://huggingface.co/spaces/shivalikasingh/calm_seafoam/blob/main/README.md) which is Apache2.0 licensed.")

    def _query_to_df(input_text, dataset, mode):
        if mode=='regular':
            return query_to_df(input_text, dataset)
        elif mode=='aligned':
            return get_overlap_and_score(query_to_df(input_text, dataset), input_text)
        else:
            return None
    
    submit_btn.click(
        _query_to_df,
        inputs=[input_text, dataset, mode],
        outputs=output_df
    )
    output_df.wrap = False

demo_blocks.launch(share=False, inline=True)



