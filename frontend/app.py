"""Personal Knowledge Agent: Streamlit client. Run from the repo root: streamlit run frontend/app.py"""
import os

import streamlit as st

from frontend import state
from frontend.api_client import ApiClient, ApiError

BACKEND_URL = os.environ.get("PKA_BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Personal Knowledge Agent", page_icon="📚")


def client() -> ApiClient:
    if state.CLIENT not in st.session_state:
        st.session_state[state.CLIENT] = ApiClient(BACKEND_URL)
    api: ApiClient = st.session_state[state.CLIENT]
    api.token = st.session_state.get(state.TOKEN)
    return api


def login_screen() -> None:
    st.title("Personal Knowledge Agent")
    login_tab, register_tab = st.tabs(["Sign in", "Create account"])
    with login_tab:
        with st.form("login"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in") and email and password:
                try:
                    session = client().login(email, password)
                    st.session_state[state.TOKEN] = session.token
                    st.session_state[state.EMAIL] = session.email
                    st.rerun()
                except ApiError as err:
                    st.error(err.message)
    with register_tab:
        with st.form("register"):
            email = st.text_input("Email ", key="reg_email")
            password = st.text_input("Password (at least 12 characters)", type="password", key="reg_pw")
            if st.form_submit_button("Create account") and email and password:
                try:
                    client().register(email, password)
                    st.success("Account created. Now sign in.")
                except ApiError as err:
                    st.error(err.message)


def home_screen() -> None:
    st.sidebar.write(f"Signed in as **{st.session_state.get(state.EMAIL)}**")
    if st.sidebar.button("Sign out"):
        try:
            client().logout()
        except ApiError:
            pass
        state.clear()
        st.rerun()
    st.title("Ask your knowledge")
    st.caption("Answers come only from your saved sources, with citations.")


if state.is_signed_in():
    home_screen()
else:
    login_screen()