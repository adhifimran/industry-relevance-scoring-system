\# Industry Relevance Scoring System



This project is an Applied NLP final project that classifies Indonesian news articles into relevant industry categories.



\## Project Overview



The system receives an Indonesian news article title and content, then predicts the most relevant industry category using a fine-tuned IndoBERT model.



The final output includes:

\- Top predicted industry label

\- Confidence score

\- Top-3 closest industries

\- Generated explanation

\- Evidence keywords

\- Supporting sentence



\## Industry Classes



The model classifies articles into 8 industry categories:

1\. Agriculture \& Fisheries

2\. Banking \& Finance

3\. Consumer, Retail \& F\&B

4\. Energy \& Mining

5\. Healthcare \& Pharma

6\. Property \& Construction

7\. Technology \& Telecom

8\. Transport \& Automotive



\## Tech Stack



\- Python

\- IndoBERT

\- PyTorch

\- Hugging Face Transformers

\- FastAPI

\- n8n

\- Docker

\- CUDA GPU Inference



\## Project Structure



```text

app/

&#x20; main.py



artifacts/

&#x20; metrics.json

&#x20; label2id.json

&#x20; id2label.json

&#x20; industry\_taxonomy.json

&#x20; indobert\_industry\_model/

&#x20;   config.json

&#x20;   tokenizer.json

&#x20;   tokenizer\_config.json

&#x20;   label2id.json

&#x20;   id2label.json

&#x20;   industry\_taxonomy.json



train\_export\_model.py

docker-compose.yml

requirements.txt

