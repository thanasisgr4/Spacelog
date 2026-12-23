FROM python:3.12-slim
WORKDIR /work
COPY requirements.lock .
RUN python -m pip install --no-cache-dir -r requirements.lock && useradd --create-home analyst
COPY . .
USER analyst
EXPOSE 8501
CMD ["python","-m","streamlit","run","app.py","--server.headless=true","--server.address=0.0.0.0","--browser.gatherUsageStats=false"]
