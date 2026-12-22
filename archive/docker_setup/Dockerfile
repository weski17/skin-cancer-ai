FROM python:3.10  # Setzt Python 3.10 als Standard

WORKDIR /app
COPY requirements.txt .

RUN pip install --upgrade pip && pip install -r requirements.txt

CMD ["python"]
