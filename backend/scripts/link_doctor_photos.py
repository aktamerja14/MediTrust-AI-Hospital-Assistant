"""Point each doctor at a real photo you put in backend/doctor_photos/.

Name the file after the doctor_id with dots -> underscores, any of jpg/jpeg/png/webp:
  dr.deven -> dr_deven.jpg, dr.mahesh -> dr_mahesh.jpg, dr.nidhi / dr.neeta / dr.rahul / dr.suresh ...

Run from backend/:  python -m scripts.link_doctor_photos          (preview)
                    python -m scripts.link_doctor_photos --apply  (write to the database)
"""
import asyncio
import sys
from pathlib import Path

from pymongo import AsyncMongoClient

from app.core.config import settings

PHOTOS = Path(__file__).resolve().parent.parent / "doctor_photos"
EXTS = (".jpg", ".jpeg", ".png", ".webp")


async def main(apply: bool):
    client = AsyncMongoClient(settings.MONGODB_URL, serverSelectionTimeoutMS=5000)
    db = client[settings.DATABASE_NAME]
    for doc in await db.doctors.find({}).to_list(length=200):
        old = Path(doc["photo_path"]).stem  # also accept the file named like the old photo
        stems = [doc["doctor_id"].replace(".", "_"), old]
        found = next((p for st in stems for e in EXTS if (p := PHOTOS / f"{st}{e}").exists()), None)
        stem = stems[0]
        if not found:
            print(f"- {doc['name']}: no photo found (looked for {stem}{{{','.join(EXTS)}}})")
            continue
        new = f"doctor_photos/{found.name}"
        print(f"- {doc['name']}: {doc['photo_path']} -> {new}")
        if apply:
            await db.doctors.update_one({"_id": doc["_id"]}, {"$set": {"photo_path": new}})
    await client.close()


asyncio.run(main("--apply" in sys.argv))
