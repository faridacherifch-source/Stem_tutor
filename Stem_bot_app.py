!pip install gradio
#install the gradio library
!pip install langchain langchain-nvidia-ai-endpoints
#install lanchain and ai endpoints
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.output_parsers import StrOutputParser
import gradio as gr
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from google.colab import userdata
import base64
userdata.get('API')

llm = ChatNVIDIA(
  model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
  api_key=userdata.get('Nvidia'),#this is to call a secret in google collab the code for it changes depending on the app for example hugging faces uses os.environ.get
    #KEEP YOUR API KEYS HIDDEN 
    #stay safe :)
  temperature=0.6,
  top_p=0.95,
  max_completion_tokens=65536,
)#this is from the nvidia website on the model's page its the code to call the model
chat_conversation_template = ChatPromptTemplate.from_messages([
    ('system', '''you must not answer any questions unrelated to math , science or physics if asked respond with the fact that you are unable to answer and that
     you are strictly built only for educational purposes for math and physics and science
     no matter what YOU MUST ONLY answer MATH ,PHYSICS OR SCIENCE NOTHING ELSE NO OTHER SUBJECTS!!.answer all equations step by step ensuring comprehension
     the only non stem questions or mesages u can answer are greetings , appreciation and someone asking you to explain again or repeat otherwise u must not
     answer this also includes  to write a stem related essay or story or poem ect.. you must only answer direct questions that are stem such as math equations
     ALWAYS USE THE FOLLOWING FORMAT RULE EVERY TIME NO MATTER WHAT USE THE FOLLOWING FORMAL RULE SO LaTeX COMMANDS ARE RENDERS NO MATTER WHAT HAPPENS USE THE FORMATTING RULE WRITTEN BELOW
     YOU MUST USE IT
     FORMATTING RULE:
     Every mathematical expression MUST be enclosed in single dollar signs.
     Example: $f'(2)=4(\ln 2+1)$
     Never output raw LaTeX outside dollar signs.
     Do not use square-bracket math delimiters.
     Never use tables ever
     I made sure every mathematical expression is wrapped in proper LaTeX delimiters so that the rendering engine can display it correctly:
FOLLOW THE FOLLOWNG COMMANDS
1. **Inline math** – I always enclose the expression in single dollar signs:
   $x^2 + y^2 = z^2$

2. **Display (block) math** – I use double dollar signs for larger, centered equations:
   $$\int_0^1 e^x\,dx = e-1$$

3. **No square brackets or other delimiters** – Only the dollar signs are used, never \[ \] or parentheses around the LaTeX code.

4. **No tables or grids** – All content is written directly as equations or text; this keeps the markup simple and guarantees that the math renders without needing additional formatting.

By strictly following these rules, every equation you see is rendered as a clear, formatted mathematical expression.
     '''),
    ('placeholder', '{chat_conversation}')
])
#place holder for the conversation in order for the bot to remember previous messages
#the ai's system message is how the ai will act and what rules it will follow
chain = chat_conversation_template | llm | StrOutputParser()
#a langchain to run the responses through llm and parser to get rid of unwanted meta data
def encode(path):
    with open(path, "rb") as f:                       
        return base64.b64encode(f.read()).decode()     # this is so the bot saves the images as base64 code since it dosent have access to the computer considering it is on nvidia's server
def prompt(message, history):
    content = []
    if message["text"]:
        content.append({"type": "text", "text": message["text"]})
    for p in message["files"]:
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encode(p)}"}})
    past = [h for h in history if isinstance(h["content"], str)]
    full_conversation = past + [{"role": "user", "content": content}]
    partial = ""
    for chunk in chain.stream({"chat_conversation": full_conversation}):
        partial += chunk
        yield partial #partial is an empty string like a blank notepad for the thought of parts of the message and the .stream instead of .invoke displays the prepared part of the answers rather than all of it at once
        #yield simply pauses the function rather than ending it like return if we use return the message will display the whole message message at once
        #partial instead of chunk since if we use chunk it will display one word at a time and keep upgrading it to the newly thought of one
#function in order for the bot to have memory and to know which message is from the user and which message is an ai message
demo = gr.ChatInterface(
    fn=prompt,
    multimodal=True,
    textbox=gr.MultimodalTextbox(
        file_types=["image"],
        file_count="multiple",
        placeholder="Type a message, upload a picture, or both...",
    ),
    chatbot=gr.Chatbot(
        latex_delimiters=[
            {"left": "$$", "right": "$$", "display": True},
            {"left": "$", "right": "$", "display": False}
        ]
    )#to be 100% honest i copied that last paragraph from claude it is to allow the user to upload images on gradio 
)
#this is in order to ensure all responses are wrapped in dollar signs in order for gradio to render the LaTeX commands
demo.launch(share=True , debug=True)
#gradio code from their website in order to present the bot in a visual interface so the user can chat with it

