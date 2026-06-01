from typing import List, Optional
from utils import load_pkl, save_pkl
import torch
import sys
import transformers
from tap import Tap

class BertExperimentArgs(Tap):
    location: str = "swamp"  # location/world name
    use_aliases: bool = True  # whether to use aliases for token names; if False, uses raw token_names

def optimize_mde(X_high: torch.Tensor, embedding_dim: int = 16, steps: int = 1000, lr: float = 0.01) -> torch.Tensor:
    with torch.no_grad():
        D_high = torch.cdist(X_high, X_high, p=2)
    
    num_blocks = X_high.shape[0]
    X_low = torch.nn.Parameter(torch.randn(num_blocks, embedding_dim) * 0.1)
    optimizer = torch.optim.Adam([X_low], lr=lr)
    
    for _ in range(steps):
        optimizer.zero_grad()
        D_low = torch.cdist(X_low, X_low, p=2)
        loss = torch.mean((D_high - D_low) ** 2)
        loss.backward()
        optimizer.step()
        
    return X_low.detach()

model = transformers.BertModel.from_pretrained('bert-base-uncased')
model.eval()
tokenizer = transformers.BertTokenizer.from_pretrained('bert-base-uncased')

args = BertExperimentArgs().parse_args()
location = args.location
prepath = f"C:\\Users\\aidan\\source\\repos\\World-GAN\\output\\block2vec\\{location}\\"
output_path = f"C:\\Users\\aidan\\source\\repos\\World-GAN\\output\\bert_embeddings\\{location}\\"

token_dict = load_pkl("representations", prepath)
token_list = list(token_dict.keys())
token_names: List[str] = [token.replace("minecraft:", "").replace("_", " ") for token in token_list]

embeddings_768 = []
with torch.no_grad():
    for token_name, token in zip(token_names, token_list):
        if args.use_aliases:
            token_alias_dict = load_pkl("aliases", output_path)
            token_alias_dict = {key.replace('_', ' '): value for key, value in token_alias_dict.items()}
            alias_text = token_alias_dict[token_name][0]
        else:
            alias_text = token_name
        ids = tokenizer.encode(alias_text)
        bert_output = model.forward(torch.tensor(ids).unsqueeze(0), encoder_hidden_states=True)
        final_layer_embeddings = bert_output[0][-1]
        embeddings_768.append(final_layer_embeddings[0])

X_high = torch.stack(embeddings_768)
embeddings_16 = optimize_mde(X_high, embedding_dim=16)

natural_token_dict = {token: emb for token, emb in zip(token_list, embeddings_16)}
save_pkl(natural_token_dict, "natural_representations", output_path)