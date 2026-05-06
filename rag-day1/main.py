import numpy as np
from sentence_transformers import SentenceTransformer 

model =SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Fever is a temporary increase in body temperature, often due to an illness.",
    "Diabetes is a disease that occurs when blood glucose is too high.",
    "Asthma is a condition in which airways narrow and swell, making breathing difficult.",
    "Heart attack symptoms include chest pain, shortness of breath, and nausea.",
    "Common cold causes a runny nose, sore throat, and sneezing.",
    "Migraine is a severe headache often accompanied by nausea and light sensitivity."
]
 
know=[]

for docs in documents:
    end=model.encode(docs)
    know.append((end,docs))

def cosine(a,b):
    dot=np.sum(a*b)
    magA=np.sqrt(np.sum((a**2)))
    magB=np.sqrt(np.sum(b**2))

    cos=dot/(magA*magB)

    return cos 


def retrieve(q,topK):
    qe=model.encode(q)
    result=[]
    for encoding,text in know:
        score=cosine(qe,encoding)
        result.append((score,text))

    result.sort(reverse=True)
    return result[:topK]

queries = [
    "I have a heart attack",
    "I am having chest pain and difficulty breathing",
    "My blood sugar is very high",
    "What is photosynthesis?"
]

def LLm(thresh):
  print(f"Running for Threshold: {thresh}")
  for q in queries:
    results = retrieve(q, topK=3)
    print(f"Query : {q}")

    filter=[(score,text) for score,text in results if score>=thresh]

    if len(filter)==0:
        print("No relevant data")
    else:    
        for score,text in filter:
            print(f" {float(score):.4f} {text} ")


LLm(0.3)
LLm(0.5)
 


