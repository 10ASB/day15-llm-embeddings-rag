"""Local retrieval and grounded generation. Install torch transformers==4.57.3 sentencepiece.
Set FLAN_DIR to a local google/flan-t5-small snapshot or allow its initial download.
"""
import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

torch.set_num_threads(2)
source = os.getenv('FLAN_DIR','google/flan-t5-small')
tok = AutoTokenizer.from_pretrained(source)
model = AutoModelForSeq2SeqLM.from_pretrained(source).eval()
notes = ['Random forests combine many decision trees.',
         'FastAPI serves predictions through an HTTP endpoint.',
         'Recall measures the fraction of actual positives detected.']

@torch.inference_mode()
def embed(texts):
    tokens = tok(texts,padding=True,return_tensors='pt')
    mask = tokens.attention_mask.unsqueeze(-1)
    hidden = model.get_encoder()(**tokens).last_hidden_state
    return torch.nn.functional.normalize((hidden*mask).sum(1)/mask.sum(1))

index = embed(notes)
@torch.inference_mode()
def answer(question):
    scores = index @ embed([question])[0]
    i = scores.argmax().item()
    prompt = f'Answer using the context. Context: {notes[i]} Question: {question}'
    output = model.generate(**tok(prompt,return_tensors='pt'),max_new_tokens=32,do_sample=False)
    return i,tok.decode(output[0],skip_special_tokens=True)

if __name__ == '__main__':
    for expected,q in enumerate(['What do random forests combine?', 'How does FastAPI serve predictions?', 'What does recall measure?']):
        i,reply = answer(q)
        print(q,reply,'Source:',notes[i])
        assert i == expected and reply.strip()
