import streamlit as st 

pgs = st.navigation([
    st.Page('app_pages/DetectionPage.py',title='Defect Detection'),
    st.Page('app_pages/Chat.py',title='Chat with an assistant')
])

pgs.run()