# Kubernetes Deployment Guide (NRP SDSC)

This guide covers deploying the RAG chatbot on NRP SDSC Kubernetes cluster with GPU pods.

---

## Architecture

- **GPU Pod**: FastAPI + LlamaIndex + Llama 3.1 8B (GPU accelerated)
- **External Services**: Supabase (database) + Qdrant Cloud (vectors)
- **Persistent Volumes**: Model cache, user uploads, index metadata

---

## Pre-requisites

1. **NRP SDSC Access**: Kubernetes cluster with GPU nodes
2. **Supabase**: Database connection string (DATABASE_URL)
3. **Qdrant Cloud**: Cluster URL + API key
4. **Docker Registry**: Push images to (e.g., Docker Hub, GHCR, or NRP registry)

---

## Step 1: Build Docker Image

Create `Dockerfile`:

```dockerfile
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# Install Python 3.10
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy app code
COPY . .

# Create directories for volumes
RUN mkdir -p /app/data /app/storage /app/models /app/judge_logs

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Run with uvicorn
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and push:

```bash
docker build -t your-registry/rag-chatbot:latest .
docker push your-registry/rag-chatbot:latest
```

---

## Step 2: Create Kubernetes Secrets

```bash
# Create namespace
kubectl create namespace rag-chatbot

# Create secrets
kubectl create secret generic rag-secrets \
  --from-literal=DATABASE_URL='postgresql://...' \
  --from-literal=QDRANT_URL='https://...' \
  --from-literal=QDRANT_API_KEY='...' \
  -n rag-chatbot
```

---

## Step 3: Create Persistent Volumes

`pvc.yaml`:

```yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: rag-models-pvc
  namespace: rag-chatbot
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 50Gi  # For Llama 3.1 8B + embeddings
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: rag-data-pvc
  namespace: rag-chatbot
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 20Gi  # User uploads
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: rag-storage-pvc
  namespace: rag-chatbot
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 5Gi  # Index metadata
```

Apply:
```bash
kubectl apply -f pvc.yaml
```

---

## Step 4: Create Deployment

`deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: rag-chatbot
  namespace: rag-chatbot
spec:
  replicas: 1  # Single GPU pod
  selector:
    matchLabels:
      app: rag-chatbot
  template:
    metadata:
      labels:
        app: rag-chatbot
    spec:
      containers:
      - name: rag-chatbot
        image: your-registry/rag-chatbot:latest
        ports:
        - containerPort: 8000
        env:
        - name: APP_BASE_DIR
          value: "/app"
        - name: VECTOR_STORE
          value: "qdrant"
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef:
              name: rag-secrets
              key: DATABASE_URL
        - name: QDRANT_URL
          valueFrom:
            secretKeyRef:
              name: rag-secrets
              key: QDRANT_URL
        - name: QDRANT_API_KEY
          valueFrom:
            secretKeyRef:
              name: rag-secrets
              key: QDRANT_API_KEY
        - name: HF_HOME
          value: "/app/models"
        resources:
          requests:
            memory: "16Gi"
            cpu: "4"
            nvidia.com/gpu: 1
          limits:
            memory: "32Gi"
            cpu: "8"
            nvidia.com/gpu: 1
        volumeMounts:
        - name: models
          mountPath: /app/models
        - name: data
          mountPath: /app/data
        - name: storage
          mountPath: /app/storage
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 60
          periodSeconds: 30
        readinessProbe:
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 90
          periodSeconds: 10
      volumes:
      - name: models
        persistentVolumeClaim:
          claimName: rag-models-pvc
      - name: data
        persistentVolumeClaim:
          claimName: rag-data-pvc
      - name: storage
        persistentVolumeClaim:
          claimName: rag-storage-pvc
      nodeSelector:
        nvidia.com/gpu.product: NVIDIA-A100-SXM4-40GB  # Adjust for NRP SDSC GPU type
```

Apply:
```bash
kubectl apply -f deployment.yaml
```

---

## Step 5: Create Service

`service.yaml`:

```yaml
apiVersion: v1
kind: Service
metadata:
  name: rag-chatbot-service
  namespace: rag-chatbot
spec:
  selector:
    app: rag-chatbot
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
  type: LoadBalancer  # or ClusterIP + Ingress
```

Apply:
```bash
kubectl apply -f service.yaml
```

---

## Step 6: Monitor Deployment

```bash
# Check pod status
kubectl get pods -n rag-chatbot

# View logs
kubectl logs -f deployment/rag-chatbot -n rag-chatbot

# Check GPU allocation
kubectl describe pod <pod-name> -n rag-chatbot | grep -A 5 "nvidia.com/gpu"

# Test health
kubectl port-forward svc/rag-chatbot-service 8000:80 -n rag-chatbot
curl http://localhost:8000/health
```

---

## Optimization Tips

### 1. **Model Pre-loading** (faster startup)
Build Docker image with models pre-downloaded:

```dockerfile
# In Dockerfile, after COPY . .
RUN python3 -c "from transformers import AutoModel, AutoTokenizer; \
    AutoModel.from_pretrained('intfloat/e5-base-v2', cache_dir='/app/models'); \
    AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B-Instruct', cache_dir='/app/models')"
```

### 2. **Horizontal Pod Autoscaling** (if multiple GPUs available)
```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: rag-chatbot-hpa
  namespace: rag-chatbot
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: rag-chatbot
  minReplicas: 1
  maxReplicas: 3
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

### 3. **Ingress** (HTTPS + domain)
```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: rag-chatbot-ingress
  namespace: rag-chatbot
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt-prod
spec:
  tls:
  - hosts:
    - rag.your-domain.com
    secretName: rag-tls
  rules:
  - host: rag.your-domain.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: rag-chatbot-service
            port:
              number: 80
```

---

## Troubleshooting

### Pod stuck in "Pending"
- Check GPU availability: `kubectl describe node <node-name>`
- Check PVC status: `kubectl get pvc -n rag-chatbot`

### Pod crashes (OOMKilled)
- Increase memory limits in deployment.yaml
- Llama 3.1 8B needs ~16GB GPU + 16GB RAM minimum

### Slow startup
- Pre-load models in Docker image
- Use faster storage for model cache PVC (SSD)

### GPU not detected
- Verify NVIDIA device plugin: `kubectl get pods -n kube-system | grep nvidia`
- Check node labels: `kubectl get nodes --show-labels | grep gpu`

---

## Cost Optimization

1. **Use spot instances** (if NRP supports) for non-critical workloads
2. **Scale to zero** when not in use (manual or via KEDA)
3. **Share GPU** across multiple small models (if workload allows)
4. **Use smaller models** for embeddings (e.g., all-MiniLM-L6-v2 instead of e5-base-v2)

---

## Next Steps

1. Set up monitoring (Prometheus + Grafana)
2. Add logging aggregation (ELK/Loki)
3. Implement request queuing for high load
4. Add authentication/authorization
5. Set up CI/CD pipeline (GitHub Actions → Docker → K8s)
