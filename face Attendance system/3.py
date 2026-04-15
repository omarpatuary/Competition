import cv2
import face_recognition
import numpy as np
import mysql.connector
import pickle
import os
import time
from datetime import datetime

# ================= CONFIG =================
CAM_INDEX = 0
TOLERANCE = 0.45   # safer accuracy
PHOTO_DIR = "photos"

MYSQL_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "",
    "database": "attendance_system"
}

os.makedirs(PHOTO_DIR, exist_ok=True)

# ================= DB =================
def get_conn():
    return mysql.connector.connect(**MYSQL_CONFIG)

def load_persons():
    conn = get_conn()
    cur = conn.cursor(dictionary=True)
    cur.execute("SELECT * FROM persons")
    rows = cur.fetchall()

    persons = []
    for r in rows:
        try:
            persons.append({
                "id": r["id"],
                "name": r["name"],
                "photo_path": r["photo_path"],
                "encoding": pickle.loads(r["encoding"])
            })
        except:
            pass

    cur.close()
    conn.close()
    return persons


def mark_attendance(pid, name):
    conn = get_conn()
    cur = conn.cursor()
    try:
        cur.execute("""
            INSERT INTO attendance (person_id, name, date, time)
            VALUES (%s, %s, CURDATE(), CURTIME())
        """, (pid, name))
        conn.commit()
    except:
        pass
    cur.close()
    conn.close()


# ================= FACE MATCH =================
def find_match(enc, persons):
    if not persons:
        return None

    encs = [p["encoding"] for p in persons]
    dists = face_recognition.face_distance(encs, enc)

    idx = np.argmin(dists)

    if dists[idx] < TOLERANCE:
        return persons[idx]

    return None


# ================= REGISTER =================
def register_person(frame, enc):
    name = input("Enter Name: ").strip()
    if not name:
        return None

    filename = f"{name}_{int(time.time())}.jpg"
    path = os.path.join(PHOTO_DIR, filename)

    cv2.imwrite(path, frame)

    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO persons (name, photo_path, encoding)
        VALUES (%s, %s, %s)
    """, (name, path, pickle.dumps(enc)))

    conn.commit()
    pid = cur.lastrowid

    cur.close()
    conn.close()

    print(f"[REGISTERED] {name}")
    return pid


# ================= MAIN =================
def main():
    cap = cv2.VideoCapture(CAM_INDEX)

    persons = load_persons()

    last_reload = 0
    RELOAD_INTERVAL = 2   # live sync every 2 sec

    last_seen = {}
    message = ""
    msg_timer = 0

    print("System Started... Press R=Register | Q=Quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        display = frame.copy()

        # ================= LIVE DB SYNC =================
        if time.time() - last_reload > RELOAD_INTERVAL:
            persons = load_persons()
            last_reload = time.time()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb)
        encs = face_recognition.face_encodings(rgb, locs)

        for (top, right, bottom, left), enc in zip(locs, encs):

            person = find_match(enc, persons)

            # ================= KNOWN =================
            if person:
                pid = person["id"]
                name = person["name"]

                if pid not in last_seen:
                    mark_attendance(pid, name)
                    message = f"{name} Attendance Done ✅"
                    msg_timer = 60
                    last_seen[pid] = time.time()

                color = (0, 255, 0)

            # ================= UNKNOWN =================
            else:
                name = "Unknown ❌"
                color = (0, 0, 255)

            cv2.rectangle(display, (left, top), (right, bottom), color, 2)
            cv2.putText(display, name, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # ================= MESSAGE =================
        if msg_timer > 0:
            cv2.putText(display, message, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            msg_timer -= 1

        cv2.imshow("Smart Attendance System", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('r'):
            if len(encs) > 0:
                register_person(frame, encs[0])

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()