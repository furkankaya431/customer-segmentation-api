# Musteri Segmentasyonu API Projesi

Bu proje, `Mall_Customers.csv` verisi uzerinde `Annual Income (k$)` ve `Spending Score (1-100)` alanlarini kullanarak `KMeans` ile 5 musteri segmenti olusturan Flask API servisidir.

## Ozellikler

- `StandardScaler + KMeans(n_clusters=5)` egitim akisi
- Model versiyonlama (`model_v1.pkl`, `model_v2.pkl`, ...)
- `metadata.json` ile aktif model, egitim tarihi ve metrik takibi
- Segment isimlerini `segment_names.json` icinde uretme
- Tekli ve toplu tahmin endpointleri
- Segment ozetleri ve filtrelenebilir musteri listesi
- `/docs` altinda interaktif Swagger dokumantasyonu
- Docker ve docker-compose ile calistirma
- GitHub Actions CI (push/PR): install -> train -> pytest
- `pytest` ile API testleri

## Proje Yapisi

- `app/__init__.py`: Flask uygulama factory ve Swagger konfigurasyonu
- `app/main.py`: API endpointleri
- `app/config.py`: Ortak yol ve artifact ayarlari
- `model/train.py`: Model egitim scripti ve versiyonlama
- `model/metadata.json`: Aktif model versiyonu ve metrikler
- `.github/workflows/ci.yml`: CI pipeline
- `data/Mall_Customers.csv`: Ornek veri
- `tests/test_api.py`: API testleri

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python model/train.py
pytest
python -m flask --app app run --host=0.0.0.0 --port=5000
```

Swagger UI: `http://localhost:5000/docs`

## API Endpointleri

- `GET /health`
- `POST /predict`
- `POST /predict/batch`
- `GET /segments`
- `GET /customers`
- `GET /model/info`

### `GET /model/info` ornek cevap

```json
{
  "active_version": 2,
  "active_model_file": "model_v2.pkl",
  "trained_at": "2026-05-01T18:10:22.123456+00:00",
  "metrics": {
    "inertia": 67.42,
    "silhouette_score": 0.553
  }
}
```

## Docker ile Calistirma

```bash
docker compose up --build
```

Servis `http://localhost:5000` adresinde ayaga kalkar.

## Notlar

- Egitim scripti calistiginda veri dosyasina `Segment` kolonu eklenir.
- Model artifactlari `model/` klasorune yazilir.
- API, metadata varsa aktif versiyon model dosyasini kullanir.