# Environment for the training code and the reports. The HAM10000 images are not part of the image;
# mount them as described in the README. Not a medical device.
FROM python:3.11-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 make \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home student
COPY --chown=student:student . .
RUN pip install --no-cache-dir -e . --no-deps && chown -R student:student /app
USER student
CMD ["make", "help"]
