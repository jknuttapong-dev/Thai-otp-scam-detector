# Thai OTP Scam Detector

Streamlit app for detecting Thai OTP scam and social engineering messages using TF-IDF, Logistic Regression, and behavioral risk scoring.

โปรเจคนี้เป็นต้นแบบสำหรับตรวจจับข้อความภาษาไทยที่พยายามหลอกให้ผู้ใช้เปิดเผยรหัส OTP หรือข้อมูลยืนยันตัวตน โดยออกแบบให้เดโมได้ง่าย อธิบายผลได้ และยังรันได้แม้ environment จะไม่ครบ 100%

## Overview

ตัวระบบผสาน 2 แนวทางเข้าด้วยกัน:

- **NLP text features** ด้วย `TF-IDF`
- **Behavioral scoring** สำหรับจับ pattern สำคัญ เช่น การขอรหัส, ความเร่งด่วน, คำสั่งให้รีบทำ, และ safe warning signals

ผลลัพธ์สุดท้ายจะแสดงเป็น `Risk Score (%)` พร้อมสรุปว่าเป็น `High Risk`, `Medium Risk`, หรือ `Safe` และมีส่วน Explainable AI ให้ดูเหตุผลที่ระบบตัดสิน

## Key Features

- วิเคราะห์ข้อความไทยจาก SMS หรือแชตแล้วแปลงเป็นคะแนนความเสี่ยง
- แสดงผลแบบเข้าใจง่ายผ่าน risk banner
- อธิบายผลด้วย behavioral rules ที่ตรวจพบ
- สรุป risk signals, safe signals, และ suppressed keywords
- รองรับ fallback tokenizer หากยังไม่ได้ติดตั้ง `PyThaiNLP`
- สร้าง `dataset.csv` อัตโนมัติเมื่อไฟล์หาย เพื่อให้เดโมไม่ล้มง่าย

## Tech Stack

- Python
- Streamlit
- pandas
- numpy
- scikit-learn
- PyThaiNLP (optional)

## Project Structure

- `app.py` แอปหลัก, model training, inference, UI, และ behavioral rules
- `dataset.csv` ชุดข้อมูลตัวอย่างภาษาไทยสำหรับ demo
- `requirements.txt` รายการ dependencies
- `project_summary.txt` สรุปภาพรวมโปรเจคและแนวทางพัฒนาต่อ

## Quick Start

ติดตั้ง dependencies:

```bash
pip install -r requirements.txt
```

รันแอป:

```bash
streamlit run app.py
```

ถ้าเครื่องไม่รู้จักคำสั่ง `streamlit`:

```bash
python -m streamlit run app.py
```

## How It Works

1. แอปโหลด `dataset.csv` หรือสร้าง default dataset อัตโนมัติถ้ายังไม่มีไฟล์
2. ข้อความภาษาไทยถูก tokenize ด้วย `PyThaiNLP` หรือ fallback tokenizer
3. ระบบสร้างฟีเจอร์ข้อความด้วย `TF-IDF`
4. ระบบคำนวณ behavioral score จากกฎเชิงพฤติกรรม
5. `Logistic Regression` ใช้ทั้ง TF-IDF และ behavioral score เพื่อคำนวณความเสี่ยง
6. หน้าแอปจะแสดงผลลัพธ์พร้อม breakdown สำหรับ Explainable AI

## Dataset Format

ไฟล์ข้อมูลควรมีโครงสร้างดังนี้:

```csv
text,label
ข้อความภาษาไทย,1
ข้อความภาษาไทย,0
```

- `label=1` หมายถึงข้อความเสี่ยงหรือหลอกลวง
- `label=0` หมายถึงข้อความปกติหรือข้อความเตือนที่ปลอดภัย

## Reliability Notes

- หากไม่มี `PyThaiNLP` แอปยังรันได้ด้วย tokenizer แบบ fallback
- หากไม่มี `dataset.csv` แอปจะสร้างชุดข้อมูลตั้งต้นให้เอง
- แนวทางนี้ช่วยลดโอกาสเดโมล่มในเครื่องใหม่หรือ environment ที่ยังเซ็ตไม่ครบ

## Use Cases

- Demo หรือ hackathon project ด้าน AI / cybersecurity
- Prototype สำหรับตรวจจับ social engineering message ภาษาไทย
- งานโชว์ไอเดียด้าน explainable risk scoring

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
