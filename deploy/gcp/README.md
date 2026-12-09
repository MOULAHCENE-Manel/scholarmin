# Déploiement gratuit sur Google Cloud (VM e2-micro « Always Free »)

> Les mêmes étapes marchent sur **Oracle Cloud Always Free** (VM ARM, jusqu'à 24 Go de RAM, plus confortable)
> ou sur une **instance EC2 AWS** du niveau gratuit. Seule la création de la VM change.

## 1. Créer la VM (gratuite)

Conditions du niveau gratuit GCP : `e2-micro`, région `us-west1`, `us-central1` ou `us-east1`,
disque *standard* de 30 Go maximum.

```bash
gcloud compute instances create scholarmind \
  --zone=us-central1-a --machine-type=e2-micro \
  --image-family=debian-12 --image-project=debian-cloud \
  --boot-disk-size=30GB --boot-disk-type=pd-standard \
  --tags=scholarmind
```

```bash
gcloud compute firewall-rules create allow-scholarmind-ui \
  --allow=tcp:8501 --target-tags=scholarmind
```

## 2. Préparer la VM

```bash
gcloud compute ssh scholarmind --zone=us-central1-a
```

Sur la VM :

```bash
# Docker
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER && newgrp docker

# e2-micro = 1 Go de RAM : on ajoute 2 Go de swap (indispensable)
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

mkdir -p ~/scholarmind/deploy
nano ~/scholarmind/.env   # coller votre .env (clés Groq/Gemini, LangSmith...)
```

⚠️ Sur la VM, le LLM passe par une API gratuite (Groq ou Gemini). N'utilisez pas Ollama sur une e2-micro.

## 3. Déployer

**Option A, automatique (GitHub Actions)**
1. Poussez sur `main` : le workflow `CI` teste le code, construit l'image et la publie sur `ghcr.io/<compte>/<repo>`.
2. Rendez le package GHCR public (GitHub > Packages > scholarmind > Package settings > Change visibility),
   ou faites `docker login ghcr.io` sur la VM.
3. Ajoutez les secrets du dépôt : `VM_HOST` (IP externe), `VM_USER`, `VM_SSH_KEY` (clé privée SSH).
4. Lancez le workflow **Deploy** (onglet Actions > Deploy > Run workflow).

**Option B, manuelle**
```bash
scp docker-compose.yml deploy/docker-compose.prod.yml <user>@<IP>:~/scholarmind/   # (prod.yml dans deploy/)
```

```bash
ssh <user>@<IP>
```

```bash
cd ~/scholarmind && export IMAGE=ghcr.io/<compte>/<repo>
docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml up -d
```

L'application est sur `http://<IP>:8501` et les traces arrivent dans LangSmith (projet `LANGSMITH_PROJECT`).

## Alternative : Cloud Run (serverless, niveau gratuit mensuel)
Chaque service peut être déployé comme service Cloud Run séparé avec la même image et une commande différente
(`--command`/`--args`). La base Chroma devient alors éphémère : à réserver à une démo.
