import gradio as gr
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from transformers import pipeline
import os

llm=ChatGroq(
    api_key=os.environ.get('GROQ_API_KEY'),
    model="llama-3.1-8b-instant",
    temperature=0.2
)

def remove_non_ascii(text):
    return ''.join(i for i in text if(ord(i) < 128))

financial_prompt=ChatPromptTemplate.from_template(
    """You are an intelligent assistant specializing in financial products.

Tasks:
- Expand acronyms (e.g., HSA → Health Savings Account (HSA))
- Convert spoken numbers to numeric financial products
- Resolve ambiguous acronyms using context
- Return:
  1. Corrected transcript
  2. List of words changed

Transcript:
{transcript}"""
)

financial_chain=(
    financial_prompt
    | llm
    | StrOutputParser()
)


template="""
Generate meeting minutes and a list of tasks based on the provided context.
Context:
{context}
Meeting Minutes:
- Key points discussed
- Decisions made
Task List:
- Actionable items with assignees and deadlines
"""

meetings_prompt=ChatPromptTemplate.from_template(template)

minutes_chain=(
    meetings_prompt
    | llm
    | StrOutputParser()
)


pipe=pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny.en",
        chunk_length_s=30,
)

def translate_audio(audio_file):

    raw=pipe(audio_file)
    transcript=remove_non_ascii(raw["text"])

    corrected_transcript= financial_chain.invoke({
        "transcript": transcript
    })
    result=minutes_chain.invoke({
        "context": corrected_transcript
    })


    output_file="meeting_minutes_and_tasks.pdf"

    with open(output_file, "w", encoding="utf-8") as file:
        file.write(result)

    return result, output_file

audio_input=gr.Audio(sources="upload", type="filepath", label="upload your file")
text_output=gr.Textbox(label="Meeting Minutes and tasks")
download_file=gr.File(label="Download the generated meetings and tasks")

iface=gr.Interface(
    fn=translate_audio,
    inputs=audio_input,
    outputs=[text_output, download_file],
    title="MinuteMind, AI Powered Meeting Assistant",
    description="Upload an audio file of a meeting. This tool will transcribe the audio, fix product-related terminology, and generate meeting minutes along with a list of tasks."
)

iface.launch(server_name="127.0.0.1", server_port=3000)
    

