from fastapi import FastAPI, HTTPException, File, UploadFile, Response
from pydantic import BaseModel
from PIL import Image, ImageDraw
from ultralytics import YOLO
import mlflow
import pandas
import io, base64

mlflow.set_tracking_uri('http://127.0.0.1:5000')
mlflow.set_experiment('NeuroVision_Experiment')
MODEL = None

MAX_IMG_SIZE = 5 * 1024 * 1024
ALLOWED_EXTENTIONS = {'.png', '.jpeg', '.jpg'}

def init():
    global MODEL
    try:
        experiment = mlflow.get_experiment_by_name('NeuroVision_Experiment')
        run_id = mlflow.search_runs(experiment.experiment_id, 'attribute.status = "FINISHED"').sort_values(by='metrics.metrics/precisionB', ascending=False).loc[0, 'run_id']
        local_path = mlflow.artifacts.download_artifacts(
            artifact_path='weights/best.pt',
            run_id=run_id
        )
        MODEL = YOLO(local_path)
        print('[+] Init Function Executed')
    except Exception as e:
        MODEL = None
        print(f'[-] Init Function Exception: {e}')

init()

app = FastAPI(title='NeuroVision Backend Predictions')

@app.post('/api/predict', predict)
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith('/image'):
        raise HTTPException(
            status_code=404, detail='Invalide Image'
        )

    if MODEL == None:
        raise HTTPException(
            status_code=500, detail='Model Not Loaded'
        )

    imgBytes = file.read()
    img = Image.open(io.BytesIO(imgBytes)).convert('RGB')

    results = MODEL.predict(img)[0]
    detected_boxes = len(results.boxes)

    if detected_boxes == 0:
        return {'status': 'success', 'message': 'no box found'}

    draw = ImageDraw(img)
    for x1, y1, x2, y2 in results.boxes.xyxy:
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)

    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return Response(buf.getvalue(), media_type='image/png')

@app.get('/api/health', health)
async def health():
    if MODEL == None:
        return {'status': 'success', 'message': 'model not loaded'}
    return {'status': 'success', 'message': 'model loaded'}