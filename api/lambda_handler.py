"""AWS Lambda serverless handler wrapping the FastAPI ASGI app via Mangum."""

from mangum import Mangum

from api.main import app

handler = Mangum(app, lifespan="auto")
