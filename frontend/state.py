"""Session state keys in one place. The token lives only in memory for this browser session."""
import streamlit as st

TOKEN = "pka_token"
EMAIL = "pka_email"
CLIENT = "pka_client"


def is_signed_in() -> bool:
    return bool(st.session_state.get(TOKEN))


def clear() -> None:
    for key in (TOKEN, EMAIL, CLIENT):
        st.session_state.pop(key, None)