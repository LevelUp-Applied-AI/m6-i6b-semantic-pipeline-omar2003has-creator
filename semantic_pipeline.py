"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline that combines named entity recognition
(Week A) with embedding-based semantic search (Week B) on a climate
article corpus.
"""

import numpy as np
import pandas as pd
import spacy
import torch
from sklearn.metrics.pairwise import cosine_similarity


def load_and_preprocess(filepath):
    """
    Load the climate articles dataset and prepare texts for processing.
    """
    try:
        # Load the CSV file
        df = pd.read_csv(filepath)
        
        # Drop rows where the text column is missing
        df = df.dropna(subset=['text'])
        
        # Recommended: Filter for English language texts to ensure pipeline coherence
        if 'language' in df.columns:
            df = df[df['language'] == 'en']
            
        # Clean text column by stripping whitespace
        df['text'] = df['text'].str.strip()
        
        return df
    except Exception as e:
        print(f"Error loading and preprocessing: {e}")
        return None


def run_ner(texts):
    """
    Run named entity recognition on a list of texts using spaCy.
    """
    # Load the small English model
    nlp = spacy.load("en_core_web_sm")
    results = []
    
    # Process each text and extract entity information
    for i, text in enumerate(texts):
        doc = nlp(text)
        for ent in doc.ents:
            results.append({
                "text_index": i,
                "entity_text": ent.text,
                "entity_label": ent.label_
            })
    
    return pd.DataFrame(results)


def compute_embeddings(texts, tokenizer, model):
    """
    Compute DistilBERT embeddings for a list of texts using mean pooling.
    """
    all_embeddings = []
    
    # Iterate through texts to compute sentence-level representations
    for text in texts:
        # Tokenize input text with standard BERT parameters
        inputs = tokenizer(
            text, 
            padding=True, 
            truncation=True, 
            max_length=512, 
            return_tensors="pt"
        )
        
        # Run forward pass without gradient calculation for efficiency
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Perform mean pooling on the last hidden state
        # Shape: [batch_size, seq_len, hidden_size] -> [hidden_size]
        embeddings = outputs.last_hidden_state.mean(dim=1)
        all_embeddings.append(embeddings.squeeze().numpy())
        
    return np.array(all_embeddings)


def semantic_search(query_emb, corpus_embeddings, corpus_texts, top_k=5):
    """
    Find the top-k most similar texts to the query using cosine similarity.
    """
    # Compute cosine similarity between the query and all documents
    # Reshape query_emb to (1, 768) to match sklearn's requirements
    similarities = cosine_similarity(query_emb.reshape(1, -1), corpus_embeddings)[0]
    
    # Get indices of the top-k results sorted by similarity score (descending)
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    # Return list of (text, similarity_score) tuples
    return [(corpus_texts[idx], similarities[idx]) for idx in top_indices]


def enrich_with_entities(search_results, entity_df, corpus_texts):
    """
    Enrich semantic search results with NER entities.
    """
    enriched_results = []
    
    for text, score in search_results:
        try:
            # Map the result text back to its original integer index
            text_index = corpus_texts.index(text)
            
            # Filter the entity DataFrame for this specific text index
            matching_entities = entity_df[entity_df['text_index'] == text_index]
            
            # Convert filtered entities to a list of dictionaries
            entity_list = [
                {"text": row['entity_text'], "label": row['entity_label']}
                for _, row in matching_entities.iterrows()
            ]
            
            # Construct the final enriched result dictionary
            enriched_results.append({
                "text": text,
                "similarity": float(score),
                "entities": entity_list
            })
        except ValueError:
            continue
            
    return enriched_results


def demonstrate_pipeline(corpus_df, entity_df, embeddings, queries,
                         tokenizer, model):
    """
    Run the full pipeline orchestration for the given queries.
    """
    pipeline_results = {}
    corpus_texts_list = corpus_df["text"].tolist()
    
    for q_text in queries:
        # 1. Compute embedding for the single query string
        query_emb = compute_embeddings([q_text], tokenizer, model)[0]
        
        # 2. Perform semantic search to find top matching documents
        search_results = semantic_search(query_emb, embeddings, corpus_texts_list)
        
        # 3. Attach extracted named entities to each result
        enriched = enrich_with_entities(search_results, entity_df, corpus_texts_list)
        
        # Map query to its corresponding results
        pipeline_results[q_text] = enriched
        
    return pipeline_results


if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel

    # Step 1: Load and Preprocess Data
    df = load_and_preprocess("data/climate_articles.csv")
    
    if df is not None:
        texts = df["text"].tolist()
        print(f"Successfully loaded {len(texts)} texts.")

        # Step 2: Named Entity Recognition
        print("Running NER on corpus...")
        entities = run_ner(texts)
        if entities is not None:
            print(f"Extracted {len(entities)} total entities.")

        # Step 3: Compute Document Embeddings
        print("Computing DistilBERT embeddings...")
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model = AutoModel.from_pretrained("distilbert-base-uncased")
        model.eval() # Set model to evaluation mode
        
        embs = compute_embeddings(texts, tokenizer, model)
        if embs is not None:
            print(f"Embedding matrix shape: {embs.shape}")

        # Step 4: Run Demonstration on Example Queries
        try:
            with open("data/example_queries.txt") as f:
                queries = [line.strip() for line in f if line.strip()]
        except FileNotFoundError:
            # Fallback queries if the file is missing
            queries = ["global warming impacts", "renewable energy solutions"]
            print("example_queries.txt not found. Using fallback queries.")

    if embs is not None and entities is not None:
        results = demonstrate_pipeline(df, entities, embs, queries, tokenizer, model)
            
        if results:
            for q, enriched in results.items():
                print("\n" + "="*60)
                print(f"QUERY: {q}")
                print("="*60)
                for i, r in enumerate(enriched[:5]): 
                    print(f"\n[Rank {i+1}] Score: {r['similarity']:.4f}")
                    print(f"Text Preview: {r['text'][:120]}...")
                    ent_summary = [f"{e['text']} ({e['label']})" for e in r['entities'][:5]]
                    print(f"Entities: {', '.join(ent_summary)}")