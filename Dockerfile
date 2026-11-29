FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Duomenys, modeliai ir grafikai sugeneruojami vaizdo kūrimo metu (atkuriamumas)
RUN python src/generate_data.py && python src/train_evaluate.py && python src/make_figures.py
EXPOSE 5000
CMD ["python", "app.py"]
