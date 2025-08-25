# FastAPI Project

Bu proje, **Çukurova Üniversitesi** için geliştirilmiş bir FastAPI tabanlı servis uygulamasıdır.  
SQL Server veritabanından alınan veriler üzerinde analiz, tahmin ve çeşitli API uç noktaları sağlamaktadır.  

## Özellikler
- FastAPI ile RESTful API geliştirme
- SQLAlchemy + pyodbc ile SQL Server bağlantısı
- Prophet ve Linear Regression kullanarak tahminleme
- Swagger (OpenAPI) arayüzü üzerinden API test imkanı
- `.env` dosyası ile gizli bilgiler (DB bağlantısı vb.) yönetimi

## Kullanım
1. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

2. Sunucuyu çalıştırın:
   ```bash
   uvicorn newfastapi:app --reload
   ```

3. Swagger arayüzüne tarayıcıdan gidin:
   ```
   http://127.0.0.1:8000/docs
   ```

## Dosya Yapısı
- `newfastapi.py`: FastAPI uygulaması (ana dosya)
- `requirements.txt`: Gerekli bağımlılıklar
- `.env`: Ortam değişkenleri (gitignore ile gizlenmiştir)

## Not
📌 Bu proje henüz **tamamlanmamıştır** ve geliştirme aşamasındadır.  
İlerleyen aşamalarda ek özellikler ve optimizasyonlar yapılacaktır.

## English Version

This project is a FastAPI-based service application developed for **Çukurova University**.  
It provides analysis, forecasting, and various API endpoints based on data retrieved from a SQL Server database.

## Features
- RESTful API development with FastAPI
- SQL Server connection using SQLAlchemy + pyodbc
- Forecasting using Prophet and Linear Regression
- API testing via Swagger (OpenAPI) interface
- Management of sensitive information (DB connection, etc.) via `.env` file

## Usage
1. Install required libraries:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the server:
   ```bash
   uvicorn newfastapi:app --reload
   ```

3. Access the Swagger interface in your browser:
   ```
   http://127.0.0.1:8000/docs
   ```

## File Structure
- `newfastapi.py`: FastAPI application (main file)
- `requirements.txt`: Required dependencies
- `.env`: Environment variables (hidden via gitignore)

## Note
📌 This project has not been fully completed yet and is still under development.  
Additional features and optimizations will be implemented in future stages.