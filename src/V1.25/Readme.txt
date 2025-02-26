Om ervoor te zorgen dat het programma werkt zonder iets te veranderen in de code is het verstandig om de folder van Chatbot in D:\Datascience te plaatsen.


handig om een klein beetje onderzoek naar te doen:
	Langchain en LlamaCpp->dit wordt gebruikt om modellen zoals Llama3 en andere modellen lokaal op je eigen laptop o.i.d te gebruiken.
	similarity search en vector indexing->dit wordt gebruikt om vergelijkingen tussen tekst te maken en snel te zoeken.
	Faiss->algoritme om door middel van similarity search tekst om te zetten naar een vectorstore
	streamlit->dit is de user interface, maar om de code uiteindelijk te snappen is dit wel handig om een beetje te snappen wat het is. 
		In het programma wordt er bijvoorbeeld veel gebruikt van session states(van streamlit). Kort gezegd zijn dit waardes die opgeslagen worden en niet opnieuw 
		hoeven geinitialiseerd wanneer een stukje code opnieuw wordt gerund(wat handig is voor bijvoorbeeld settings)
	

Verder zijn er een paar interessante stukken code waar jullie alvast naar kunnen kijken:
	Chatbot_model.py->hier staat code in om het model aan te maken zodat deze gebruikt kan worden in de chatbot:
		def init_model():-> het initialiseren van het model. Handig om alvast een beetje te kijken wat alle instellingen zijn die worden gebruikt.
		def init_conversation_chain(vectorstore, llm, chat_box):-> dit is de conversation chain van de chatbot, waarbij een template wordt gebruikt in 
		combinatie met een retriever(algoritme/functie om informatie uit bestanden te zoeken en mee te geven aan de template). Deze template wordt 
		als tekst doorgestuurd naar de large language model om een antwoord te genereren.
	embeddings.py->hier staat code in om pdf bestanden om te zetten naar stukken tekst en daarna om te zetten naar een vectorstore wat als informatie retriever	
		wordt gebruikt voor de chatbot(dit is vrij complex om uit te leggen via tekst, dus als er interesse is kan ik dit een keer uitleggen)
		process_pdf():->het omzetten van pdf naar tekst, tabellen en Table of Contents
		create_vectorstore_from_chunks()->de omgezette tekst, tabellen en table of contents worden omgezet in chunks(chunks zijn stukjes van de tekst,
		bijvoorbeeld 100 woorden die worden gebruikt om in combinatie met Faiss een index te genereren waarbij heel makkelijk en snel gezocht kan worden naar
		informatie wat te maken heeft met de vraag. Handig is om een beetje uit te zoeken wat Faiss, similarity search en embeddings vectorstore is:
		https://engineering.fb.com/2017/03/29/data-infrastructure/faiss-a-library-for-efficient-similarity-search/ ->in dit voorbeeld worden plaatjes gebruikt
		als voorbeeld, maar dit kan ook met tekst.
	Uploader_Settings.py->hier staat code om instellingen aan te passen door middel van de user interface van streamlit.
		model_dropdown()->hier worden uiteindelijk model namen toegevoegd van de modellen die wij willen testen en gedownload hebben. 
		De modellen staan in D:\Datascience\Chatbot\Models.
	Chatbot_Screen.py->hier staat code voor het algemeen gebruik van de chatbot.
		def handle_userinput():->dit is de code wat ervoor zorgt dat er een antwoord wordt gegenereerd en direct op het scherm laat zien.
		de input is een vraag en de output is een antwoord. het antwoord bestaat uit twee delen, het gegenereerde antwoord van de large language model op 
		basis van de context(gevonden invormatie uit de bestanden) en de locatie van de gevonden informatie.

in de folder Chatbot zijn is er onderscheid te maken tussen twee programma's, namelijk Uploader en Chatbot. De uploader wordt gebruikt om pdf bestanden te uploaden
die gebruikt kunnen worden in de Chatbot. Om de uploader te starten, druk je simpelweg op uploader.bat. Voor de chatbot is dit chatbot.bat.

inlog:
user:admin
password:admin_password

		
		
		