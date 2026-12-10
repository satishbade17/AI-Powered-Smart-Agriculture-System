# AI-Powered Smart Agriculture System (software-only)

Python · ML · Deep Learning · Generative AI · Streamlit · HTML/CSS

## Quick start
```bash
pip install -r requirements.txt
python training/make_demo_data.py     # synthetic demo data (replace with Kaggle data later)
python training/train_crop.py
python training/train_yield.py
python training/train_disease.py --epochs 8   # needs data/plantvillage/<class>/*.jpg
export ANTHROPIC_API_KEY=sk-...       # optional, enables the GenAI assistant
streamlit run app.py
```

## Real datasets (use for final submission)
- Crop: Kaggle "Crop Recommendation Dataset" -> `data/Crop_recommendation.csv`
- Yield: Kaggle "Crop Yield in Indian States" -> `data/crop_yield.csv` (columns State, Crop, Season, Area, Annual_Rainfall, Fertilizer, Pesticide, Yield)
- Disease: PlantVillage -> `data/plantvillage/<ClassName>/*.jpg`
- Prices: Agmarknet / data.gov.in -> CSV with `date,price`
- Knowledge base: add ICAR / FAO / agri-department text files to `data/knowledge/`

## Deploy free
Push to GitHub -> share.streamlit.io -> main file `app.py`; add `ANTHROPIC_API_KEY` under Secrets.

## Structure
app.py (home) · pages/ (7 modules) · utils/ (api, irrigation, simulator, genai/RAG, db, pdf_report, ui) ·
training/ (data + train scripts) · models/ · assets/style.css
