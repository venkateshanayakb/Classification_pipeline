import firebase_admin
from firebase_admin import credentials, firestore

# Load service key file
cred = credentials.Certificate("serviceAccountKey.json")

# Avoid initializing multiple times
if not firebase_admin._apps:
    firebase_admin.initialize_app(cred)

db = firestore.client()