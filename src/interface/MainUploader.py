# -*- coding: utf-8 -*-
"""
Created on Thu May 16 13:16:09 2024

This is the main file of the uploader that is called by streamlit to run the program

@author: JasperV
"""

import streamlit as st

from UserManagement  import UserManagement
from AppSettings import AppSettings
#from FileHandler import FileHandler
#from UIHandler import UIHandler
#from VectorStoreManager import VectorStoreManager
from AppUploader import AppUploader
directory_path = 'D:\\Datascience\\Chatbot\\Code\\pdf--faiss-databases'


#the main function that is called by the streamlit UI.
def main():
    st.set_page_config(page_title="chatbot doc uploader", page_icon="EKB_Beeldmerk.jpg")
    settingsapp=AppSettings()
    settingsapp.exist_settings()
    userManagement = UserManagement()
    appuploader=AppUploader()

    # Run the app
    if st.session_state.logged_in["current_screen"]=="login":
         userManagement.login_screen()
    elif st.session_state.logged_in["current_screen"]=="settings":
         settingsapp.settings_screen()


    settingsapp.settings_screen()
    if st.session_state.logged_in["as_admin"]:
        st.write(st.session_state)
    #initialize sessionstates for Login_Upload_Saving(login page, upload page and loading/saving page)\

    #Initialize session states
    UserManagement.initialize_session_states()
    appuploader.initialize_SessionStates()
    if st.session_state.logged_in["current_screen"]=="login":
        UserManagement.login_screen()
    elif st.session_state.logged_in["current_screen"]=="settings": 
        settingsapp.settings_screen()
        # if st.session_state.logged_in["as_admin"]:
        #     st.write(st.session_state)
    elif st.session_state.logged_in['current_screen']=="uploader":
        appuploader.Upload_section()
        appuploader.Saved_vectorstores_section()
    st.write(st.session_state)
 
    
        
    
if __name__=='__main__':
    main()