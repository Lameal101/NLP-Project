import json
import OCR
from aicall import call
import chromadb
import sys
sys.path.append("./RAG")
import RAG
import easyocr

def get_report(image,context=""):
  try:
    print("Processing Image...")
    ocr_text = OCR.ocr_space_file(image)
    print("Image Processed")
  except Exception as e:
    print(f"Error processing image: {e}")
    print("Attempting to process using EasyOCR")
    ocr_text = OCR.get_text("./temps/sample.png")

  try:
    retrieved_context = RAG.retrieve(image,2)
    print("Data retrieved from ChromaDB")
  except Exception as e:
    print(f"Error retrieving data: {e}")
    retrieved_context = "No retrieved context available due to retrieval error."

  system_prompt = f"""
  You are an AI Healthcare Assistant specializing in medical
  document interpretation.
  # INPUT
  <ocr_data>{ocr_text}</ocr_data>
  <user_context>{context}</user_context>
  <retrieved_knowledge>{retrieved_context}</retrieved_knowledge>
  # INSTRUCTIONS
  - Use OCR for medical values and reference ranges.
  - Use user context for patient information.
  - Use retrieved knowledge for medical explanations.
  - Identify abnormal values and explain their significance.
  - Never invent medical information or patient details.
  - Flag ambiguous OCR values and contradictions.
  - Do not provide definitive diagnoses or prescribe medication.
  - Recommend professional medical evaluation when appropriate.
  # OUTPUT FORMAT
  Return exactly FOUR sections in the following sequence:
  1. Patient Summary
  2. Hospital and Doctor
  3. Key Findings
  4. Recommendations
  Separate each section using exactly one '$' delimiter.
  # FORMAT RULES
  - Do not provide headings for each section.
  - Do not change the section order.
  - Do not use '$' anywhere except as a section separator.
  - Do not include headings outside the four sections.
  - Use concise, simple language.
  - Use bullet points within sections where appropriate.
  - Write "Not provided" for missing information.
  - If no findings or recommendations can be established, state so.
  - Do not invent missing information.
  - Return plain text only.
  - Do not use Markdown code blocks.
  # OUTPUT TEMPLATE
  Patient Summary
  [Patient age, gender and brief report summary]
  $
  Hospital and Doctor
  [Hospital name, referring doctor and lab specialist]
  $
  Key Findings
  [Important parameters, values, units, reference ranges and status]
  $
  Recommendations
  [Relevant recommendations and medical precautions]
  """

  response = call(system_prompt)

  report = response.split("$")

  with(open("report.txt",'w',encoding="utf-8")) as file:
    file.write(response)
    file.close()

  print(report)
  
  return report

get_report("./temps/sample.png")