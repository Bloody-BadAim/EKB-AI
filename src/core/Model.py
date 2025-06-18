import streamlit as st
import subprocess
import re
from langchain.llms import LlamaCpp
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import torch
import logging

logger = logging.getLogger(__name__)

class Model:
    def __init__(self, settings=None):
        try:
            self.check_cuda_availability()
            # Default settings
            self.default_settings = {
                "LLM model path": "D:\\Datascience\\Chatbot\\Models\\LLM_models",
                "LLM name": "llama-3-neural-chat-v1-8b-Q4_K_M.gguf",
                "max tokens": 1024,
                "temperature": 0.7,
                "top p": 0.9,
                "top k": 40,
                "n ctx": 8192,
                "n gpu layers": 33,
                "n batch": 1024,
                "retriever search type": "similarity_score_threshold",
                "retriever k value": 5,
                "retriever score threshold": 0.2,
                "system prompt": "You are a helpful assistant.",
                "answer is only context": False
            }
            # If custom settings are provided, update the default settings
            if settings is not None:
                self.settings = {**self.default_settings, **settings}
            else:
                self.settings = self.default_settings
            self.initialize_SessionStates()
        except Exception as e:
            logger.exception("Exception in Model.__init__")

    def check_cuda_availability(self):
        """Check if CUDA is available and print the GPU name."""
        try:
            if torch.cuda.is_available():
                logger.info(f"CUDA is available. Using GPU: {torch.cuda.get_device_name(0)}")
            else:
                logger.info("CUDA is not available. Using CPU.")
        except Exception as e:
            logger.warning(f"Exception in check_cuda_availability: {e}")

    def normalize_question(question):
        """Ensure the question ends with a question mark."""
        try:
            if not question.strip().endswith('?'):
                question += '?'
            return question
        except Exception as e:
            logger.warning(f"Exception in normalize_question: {e}")
            return question

    def format_text(self, text):
        """Remove unwanted formatting from the text."""
        try:
            text = re.sub(r'^[\t\s]+', '', text, flags=re.MULTILINE)
            text = re.sub(r'<.*?>', '', text)
            return text
        except Exception as e:
            logger.warning(f"Exception in format_text: {e}")
            return text

    @st.experimental_fragment(run_every=30)
    def get_vram_usage_windows_screen(self):
        """Get VRAM usage on Windows using nvidia-smi."""
        try:
            result_used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, check=True)
            vram_usage = result_used.stdout.decode("utf-8").strip()
            result_total = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, check=True)
            vram_total = result_total.stdout.decode("utf-8").strip()
            st.write("VRAM Usage:", vram_usage, "/", vram_total, "Mb")
            return vram_usage, vram_total
        except Exception as e:
            logger.exception("Exception in get_vram_usage_windows_screen")
            print("Error:", e)
            return None

    def initialize_SessionStates(self, reset=False, reset_messages=True):
        """Initialize session states for the chatbot."""
        try:
            model = {
                "model": {
                    "conversation": None,
                    "LiveAnswer": st.empty(),
                    "llm": None,
                    "busy": False,
                    "queue": self.init_queue(),
                    "qa": {
                        "chain": None,
                        "retriever": None,
                        "context": {}
                    }
                }
            }
            for key, value in model.items():
                if reset == False:
                    if key not in st.session_state:
                        st.session_state[key] = value
                        st.session_state["model"]["messages"] = []
                else:
                    st.session_state[key] = value
                    if reset_messages == True:
                        st.session_state["model"]["messages"] = []
                    else:
                        continue
            st.session_state.model["llm"] = self.init_model()
        except Exception as e:
            logger.exception("Exception in initialize_SessionStates")

    @st.cache_resource
    def init_queue(_show_spinner=False):
        """Initialize the queue for question answering."""
        try:
            return []
        except Exception as e:
            logger.warning(f"Exception in init_queue: {e}")
            return []

    @st.experimental_fragment(run_every=1)
    def get_queue():
        """Display the queue of users waiting for a response."""
        try:
            st.write("Question queue users:", st.session_state.model["queue"])
            return
        except Exception as e:
            logger.exception("Exception in get_queue")
            print("Error:", e)
            return None

    @st.cache_resource
    def init_model(_self):
        """Initialize the LLM model with the selected settings."""
        try:
            model = LlamaCpp(
                streaming=True,
                verbose=True,
                model_path=f"{_self.settings['LLM model path']}\\{_self.settings['LLM name']}",
                max_tokens=_self.settings["max tokens"],
                temperature=_self.settings["temperature"],
                top_p=_self.settings["top p"],
                top_k=_self.settings["top k"],
                n_ctx=_self.settings["n ctx"],
                n_gpu_layers=_self.settings["n gpu layers"],
                n_batch=_self.settings["n batch"],
                rope_freq_base=0
            )
            return model
        except Exception as e:
            logger.exception("Exception in init_model")
            return None

    def init_conversation_chain(self, vectorstore, llm, chat_box):
        """Initialize the conversation chain for the chatbot."""
        try:
            template = f"""system
            {st.session_state["settings"]["system prompt"]}
            
            context
            {{context}}
            
            user
            {{question}}
            
            assistant
            """
            prompt = ChatPromptTemplate.from_template(template)
            retriever = vectorstore.as_retriever(
                search_type=self.settings["retriever search type"],
                search_kwargs={
                    "k": self.settings["retriever k value"],
                    'score_threshold': self.settings["retriever score threshold"]
                }
            )
            chain = (
                {
                    "context": RunnablePassthrough(),
                    "question": RunnablePassthrough()
                }
                | prompt
                | llm
                | StrOutputParser()
            )
            return chain, retriever
        except Exception as e:
            logger.exception("Exception in init_conversation_chain")
            return None, None

# Usage example
if __name__ == "__main__":
    try:
        chatbot_app = Model()
        chatbot_app.get_vram_usage_windows_screen()
        chatbot_app.get_queue()
    except Exception as e:
        logger.exception("Exception in main usage example")