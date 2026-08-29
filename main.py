from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline
from PIL import Image
import io

app = FastAPI()

# Autoriser les requêtes venant de votre Space Hugging Face
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chargement du modèle de classification
classifier = pipeline("image-classification", model="google/vit-base-patch16-224")

TRANSLATIONS = {
    "tarsier": "Tarsier",
    "orangutan": "Orang-outan",
    "gorilla": "Gorille",
    "chimpanzee": "Chimpanzé",
    "mandrill": "Mandrill",
    "baboon": "Babouin",
    "lemur": "Lémurien",
    "sloth": "Paresseux",
    "giraffe": "Girafe",
    "leopard": "Léopard",
    "cheetah": "Guépard",
    "lion": "Lion",
    "tiger": "Tigre",
    "owl": "Chouette / Hibou",
    "eagle": "Aigle",
    "tabby": "Chat domestique",
    "egyptian cat": "Chat domestique"
}

@app.post("/predict")
async def predict_animal(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    results = classifier(image)
    
    if not results:
        return {"animal": "Espèce non identifiée"}
        
    top_label = results[0]["label"].lower()
    
    for key, name_fr in TRANSLATIONS.items():
        if key in top_label:
            return {"animal": name_fr}
            
    raw_name = results[0]["label"].split(',')[0].strip()
    return {"animal": raw_name.capitalize()}
