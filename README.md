# Step 01- Create and activate an environemt
```
conda create -n mchatbot python=3.8 -y
```

```bash
conda activate mchatbot
```

# step 02-install the requirements
```bash
pip install -r requirements.txt
```

# initalize the pinecone database

# Download the quantize model from the link provided in model folder & keep the model in the model directory

```ini
# Download the Llama 2 Model:

llama-2-7b-chat.ggmlv3.q4_0.bin

# from the following link
https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML/tree/main
```

```bash
# run the following command
python store_index.py
```

```bash
#finally run the following command
python app.py
````

# Techstack used
-python 3.8
-Langchain
-Flask
-Meta Llama
- Pinecone
- pincone-client