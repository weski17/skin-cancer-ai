FROM python:3.10  # Sets Python 3.10 as the default

WORKDIR /app
COPY requirements.txt .

RUN pip install --upgrade pip && pip install -r requirements.txt

CMD ["python"]
