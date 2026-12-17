# NOVA - Neural Operational Virtual Assistant
# Requirements: pip install openai langchain langchain-community langchain-ollama langchain-chroma numpy==1.26.3 chromadb==0.4.22 fastapi pydub SpeechRecognition pyttsx3 python-dotenv google-search-results pyaudio
import os
import time
import threading
import sys
import speech_recognition as sr
import pyttsx3
import requests
import subprocess
import importlib.util
from dotenv import load_dotenv

# Conditional imports to handle missing packages
try:
    # Try importing from updated packages first (preferred)
    try:
        from langchain_ollama import OllamaLLM as Ollama
        print("Using updated langchain-ollama package")
    except ImportError:
        from langchain_community.llms.ollama import Ollama
        print("Using legacy langchain_community.llms.ollama")
        
    try:
        from langchain_ollama import OllamaEmbeddings
        print("Using updated langchain-ollama embeddings")
    except ImportError:
        from langchain_community.embeddings.ollama import OllamaEmbeddings
        print("Using legacy OllamaEmbeddings")
        
    try:
        from langchain_chroma import Chroma
        print("Using updated langchain-chroma package")
    except ImportError:
        from langchain_community.vectorstores import Chroma
        print("Using legacy Chroma from community")
        
    from langchain.agents import initialize_agent, Tool
    from langchain.agents.agent_types import AgentType
    from langchain.chains import RetrievalQA
    from langchain.text_splitter import CharacterTextSplitter
    from langchain_community.document_loaders import TextLoader
    
    try:
        from langchain_community.utilities import SerpAPIWrapper
    except ImportError:
        print("SerpAPIWrapper not available - will use dummy search")
        SerpAPIWrapper = None
except Exception as e:
    print(f"Error importing LangChain components: {e}")
    print("Some features may not be available")

# Diagnostic section moved to configuration area

# Diagnostic information
print(f"Python executable: {sys.executable}")
print(f"Python path: {sys.path}")

# Load environment variables
load_dotenv()
# If you don't have a .env file, uncomment and add your API key here:
# os.environ["SERPAPI_API_KEY"] = "<your SerpAPI key>"  # key removed; set it in .env

# Configuration
# Auto-detect if PyAudio is available
try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
    print(f"PyAudio found at: {pyaudio.__file__}")
    print(f"PyAudio version: {pyaudio.__version__}")
except ImportError as e:
    PYAUDIO_AVAILABLE = False
    print(f"PyAudio import error: {e}")
    print("Voice features will be disabled")
    
    # Try to auto-install PyAudio if running interactively
    if sys.stdout.isatty():
        try:
            print("Attempting to install PyAudio automatically...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "pyaudio"])
            import pyaudio
            PYAUDIO_AVAILABLE = True
            print("PyAudio installed successfully!")
        except Exception as install_error:
            print(f"Could not auto-install PyAudio: {install_error}")
            print("Please install manually: pip install pyaudio")

# Set voice mode based on PyAudio availability
USE_VOICE = PYAUDIO_AVAILABLE  # Will be True if PyAudio is available

print("Starting NOVA initialization...")

# -----------------------------
# Text-to-Speech Setup
# -----------------------------
print("Initializing Text-to-Speech...")
try:
    speaker = pyttsx3.init()
    print("Text-to-Speech initialized successfully")
except Exception as e:
    print(f"Error initializing Text-to-Speech: {e}")
    USE_VOICE = False
    print("Falling back to text-only mode")

def speak(text):
    print("NOVA:", text)
    if USE_VOICE:
        try:
            speaker.say(text)
            speaker.runAndWait()
        except Exception as e:
            print(f"TTS Error: {e}")

# -----------------------------
# Speech-to-Text Setup
# -----------------------------
print("Initializing Speech-to-Text...")
recognizer = sr.Recognizer()

def listen():
    # If voice mode is disabled, just take text input
    if not USE_VOICE:
        return input("You: ")
        
    try:
        # Make sure PyAudio is available for Microphone
        if not PYAUDIO_AVAILABLE:
            raise ImportError("PyAudio not available")
            
        with sr.Microphone() as source:
            print("Listening...")
            # Adjust for ambient noise
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            
        try:
            result = recognizer.recognize_google(audio)
            print(f"Recognized: {result}")
            return result
        except sr.UnknownValueError:
            print("Could not understand audio")
            return input("I didn't catch that. Please type your query: ")
        except sr.RequestError as e:
            print(f"Speech service error: {e}")
            return input("Speech recognition service unavailable. Please type your query: ")
    except Exception as e:
        print(f"Microphone error: {e}")
        return input("Microphone not working. Please type your query: ")

# -----------------------------
# Wake Word Configuration
# -----------------------------
wake_word = "NOVA"  # Neural Operational Virtual Assistant
def wait_for_wake_word():
    global USE_VOICE  # Moved global declaration to the beginning of the function
    
    if not USE_VOICE:
        # In text-only mode, just return to proceed to text input
        return
        
    print(f"Waiting for wake word ('{wake_word}')...")
    print("Say the wake word or type 'text' to switch to text input mode")
    
    tries = 0
    max_tries = 3
    
    while tries < max_tries:
        tries += 1
        command = listen().lower()
        
        # Check for wake word or manual override
        if wake_word.lower() in command:
            speak("Yes?")
            return
        elif "text" in command:
            print("Switching to text input mode")
            USE_VOICE = False
            return
    
    # After max tries, offer text mode
    print(f"No wake word detected after {max_tries} attempts. Switching to text input mode.")
    USE_VOICE = False
    return

# -----------------------------
# LLM Setup (Ollama)
# -----------------------------
print("Initializing LLM...")
try:
    llm = Ollama(model="llama3")
    print("LLM initialized successfully")
except Exception as e:
    print(f"Error initializing LLM: {e}")
    raise

try:    
    embeddings = OllamaEmbeddings()
    print("Embeddings initialized successfully")
except Exception as e:
    print(f"Error initializing embeddings: {e}")
    raise

# -----------------------------
# Vector Store Memory
# -----------------------------
print("Setting up Vector Store...")
persist_directory = 'memory_store'
if not os.path.exists(persist_directory):
    os.mkdir(persist_directory)

# Creating a Chroma instance with error handling
try:
    vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    print("Vector store initialized successfully")
except Exception as e:
    print(f"Error initializing vector store: {e}")
    try:
        # Fallback to initialize without persistence if there's an issue
        vectorstore = Chroma(embedding_function=embeddings)
        print("Using non-persistent vector store as fallback")
    except Exception as e2:
        print(f"Critical error with vector store: {e2}")
        raise

retriever = vectorstore.as_retriever()
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# -----------------------------
# Web Search Tool
# -----------------------------
print("Setting up Web Search...")
try:
    # Check if google-search-results is installed
    if importlib.util.find_spec("serpapi") and SerpAPIWrapper is not None:
        search = SerpAPIWrapper()
        print("SerpAPIWrapper initialized successfully")
    else:
        raise ImportError("serpapi module not found")
except Exception as e:
    print(f"Error initializing SerpAPIWrapper: {e}")
    # Try to auto-install the package
    if sys.stdout.isatty():
        try:
            print("Attempting to install google-search-results...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "google-search-results"])
            from langchain_community.utilities import SerpAPIWrapper
            search = SerpAPIWrapper()
            print("SerpAPIWrapper installed and initialized successfully")
        except Exception as install_error:
            print(f"Could not auto-install google-search-results: {install_error}")
            # Fallback to dummy search
            def dummy_search(query):
                return f"Search functionality unavailable. Would have searched for: {query}"
            search = type('obj', (object,), {'run': lambda self, x: dummy_search(x)})()
            print("Using dummy search as fallback")
    else:
        # Provide a fallback dummy search function
        def dummy_search(query):
            return f"Search functionality unavailable. Would have searched for: {query}"
        search = type('obj', (object,), {'run': lambda self, x: dummy_search(x)})()
        print("Using dummy search as fallback")

tools = [
    Tool(
        name="Search",
        func=search.run,
        description="Useful for searching the web to answer questions."
    ),
    Tool(
        name="Memory Retrieval",
        func=qa.run,
        description="Access prior knowledge and memory."
    )
]

# -----------------------------
# LangChain Agent Setup
# -----------------------------
print("Initializing Agent...")
agent = initialize_agent(
    tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True
)

# -----------------------------
# Memory Save Function
# -----------------------------
def save_to_memory(text):
    try:
        with open("temp_input.txt", "w") as f:
            f.write(text)
        loader = TextLoader("temp_input.txt")
        docs = loader.load()
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        docs = text_splitter.split_documents(docs)
        vectorstore.add_documents(docs)
        vectorstore.persist()
        os.remove("temp_input.txt")
        print("Memory saved successfully")
    except Exception as e:
        print(f"Error saving memory: {e}")

# -----------------------------
# Main Assistant Loop
# -----------------------------
def assistant_loop():
    global USE_VOICE  # Add global declaration at the beginning of the function
    
    print("\n" + "="*50)
    print("NOVA fully initialized!")
    print("="*50)
    
    # Determine the mode
    mode_msg = "Ready in TEXT-ONLY mode." if not USE_VOICE else "Ready in VOICE mode."
    print(mode_msg)
    
    speak("NOVA online. Ready to assist.")
    
    if USE_VOICE:
        print("Say 'NOVA' to activate, or type 'text' to switch to text-only mode")
    
    while True:
        try:
            if USE_VOICE:
                wait_for_wake_word()
                
            # Get command
            command = listen()
            
            # Check for exit commands
            if command.lower() in ["quit", "exit", "shutdown"]:
                speak("Shutting down.")
                break
                
            # Check for mode switch command
            if command.lower() == "voice mode" and not USE_VOICE and PYAUDIO_AVAILABLE:
                USE_VOICE = True
                speak("Voice mode activated.")
                continue
            elif command.lower() == "text mode" and USE_VOICE:
                USE_VOICE = False
                print("Switched to text-only mode.")
                continue
                
            # Process the command if not empty
            if command.strip():
                print("User:", command)
                try:
                    response = agent.run(command)
                    print("NOVA:", response)
                    if USE_VOICE:
                        speak(response)
                    save_to_memory(f"User: {command}\nNOVA: {response}")
                except Exception as e:
                    error_msg = f"I encountered an error: {str(e)}"
                    print("ERROR:", error_msg)
                    speak("Sorry, I encountered an error processing your request.")
            
            # Small pause before next iteration
            time.sleep(0.5)
                
        except KeyboardInterrupt:
            print("\nKeyboard interrupt detected.")
            speak("Shutting down due to keyboard interrupt.")
            break
        except Exception as e:
            print(f"Unexpected error in main loop: {e}")
            print("Continuing...")
            time.sleep(1)

if __name__ == "__main__":
    try:
        print("Starting NOVA Assistant...")
        assistant_loop()
    except Exception as e:
        print(f"A critical error occurred: {e}")
        # Keep terminal open on error
        input("Press Enter to exit...")
    finally:
        # Always keep the window open until user presses Enter
        print("\nNOVA session ended.")
        input("Press Enter to close this window...")