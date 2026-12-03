import streamlit as st
from supabase import create_client


def get_supabase_client():
    """Create and retain a Supabase client for this Streamlit session."""

    if "supabase_client" not in st.session_state:
        url = st.secrets["supabase"]["url"]
        key = st.secrets["supabase"]["publishable_key"]

        st.session_state["supabase_client"] = create_client(url, key)

    return st.session_state["supabase_client"]


def render_authentication():
    """Display Sign In and Sign Up pages."""

    if st.session_state.get("auth_user"):
        return True

    # -------- AUTHENTICATION PAGE DESIGN --------
    st.markdown(
        """
        <style>

/* Center authentication container */
div[data-testid="stMainBlockContainer"] {
    max-width: 650px !important;
    width: calc(100% - 32px) !important;
    margin-left: auto !important;
    margin-right: auto !important;
}

/* Center heading and subtitle */
div[data-testid="stMainBlockContainer"] h1 {
    text-align: center !important;
}

div[data-testid="stMainBlockContainer"]
[data-testid="stCaptionContainer"] {
    text-align: center !important;
}

/* Center Sign In and Sign Up tabs */
div[data-testid="stTabs"] [role="tablist"] {
    justify-content: center !important;
}

/* Mobile adjustments */
@media (max-width: 480px) {
    div[data-testid="stMainBlockContainer"] {
        width: calc(100% - 24px) !important;s
        padding-top: 2rem !important;
    }
}

        /* Login page background */
        .stApp {
            background: #F4F6FA;
        }

        /* Center login content */
      /* Center authentication content */
div[data-testid="stMainBlockContainer"] {
    max-width: 780px !important;
    width: 100% !important;
    margin-left: auto !important;
    margin-right: auto !important;
    padding-top: 3rem !important;
    padding-bottom: 3rem !important;
}

/* Responsive mobile layout */
@media (max-width: 768px) {
    div[data-testid="stMainBlockContainer"] {
        padding: 1.5rem 1rem !important;
    }
}

        /* Login heading */
        h1 {
            color: #17243A !important;
            font-size: 2.5rem !important;
            font-weight: 750 !important;
        }

        /* Subtitle */
        section.main [data-testid="stCaptionContainer"] {
            color: #64748B;
        }

        /* Login and signup forms */
        div[data-testid="stForm"] {
            background: #FFFFFF;
            padding: 22px;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            box-shadow: 0 4px 16px rgba(23,36,58,0.06);
        }

        /* Input fields */
        div[data-testid="stTextInput"] input {
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            color: #17243A;
        }

        /* Submit buttons */
        div[data-testid="stForm"] button {
            background: #2563EB;
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            min-height: 42px;
        }

        div[data-testid="stForm"] button:hover {
            background: #1D4ED8;
            color: #FFFFFF;
        }

        /* Tabs */
        div[data-testid="stTabs"] button {
            font-weight: 600;
        }

        /* Mobile */
        @media (max-width: 768px) {
            section.main > div.block-container {
                padding: 1.5rem 1rem;
            }

            h1 {
                font-size: 2rem !important;
            }

            div[data-testid="stForm"] {
                padding: 14px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Lens CustomerIQ")
    st.caption("Sign in or create an account to access your dashboard.")

    login_tab, signup_tab = st.tabs(["Sign In", "Sign Up"])

    # -------- SIGN IN --------
    with login_tab:
        with st.form("login_form"):
            email = st.text_input("Email Address")
            password = st.text_input(
                "Password",
                type="password"
            )

            login_button = st.form_submit_button(
                "Sign In",
                use_container_width=True
            )

        if login_button:
            if not email.strip() or not password:
                st.warning("Please enter your email and password.")
            else:
                try:
                    client = get_supabase_client()

                    response = client.auth.sign_in_with_password({
                        "email": email.strip(),
                        "password": password
                    })

                    user = response.user

                    if user:
                        st.session_state["auth_user"] = {
                            "id": user.id,
                            "email": user.email
                        }

                        st.success("Login successful!")
                        st.rerun()  

                except Exception as e:
                    st.error(f"Login failed: {type(e).__name__}: {e}")

    # -------- SIGN UP --------
    with signup_tab:
        with st.form("signup_form"):
            new_email = st.text_input("Email Address", key="signup_email")

            new_password = st.text_input(
                "Create Password",
                type="password",
                key="signup_password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password"
            )

            signup_button = st.form_submit_button(
                "Create Account",
                use_container_width=True
            )

        if signup_button:
            if not new_email.strip() or not new_password:
                st.warning("Please complete all fields.")

            elif len(new_password) < 8:
                st.warning("Password must contain at least 8 characters.")

            elif new_password != confirm_password:
                st.warning("Passwords do not match.")

            else:
                try:
                    client = get_supabase_client()

                    response = client.auth.sign_up({
                        "email": new_email.strip(),
                        "password": new_password
                    })

                    if response.session and response.user:
                        st.session_state["auth_user"] = {
                            "id": response.user.id,
                            "email": response.user.email
                        }

                        st.success("Account created successfully!")
                        st.rerun()

                    else:
                        st.success(
                            "Account created! Please verify your email "
                            "before signing in."
                        )

                except Exception:
                    st.error(
                        "Could not create your account. "
                        "Please check your email or try again."
                    )


def logout():
    """Sign out the current user."""

    try:
        if "supabase_client" in st.session_state:
            st.session_state["supabase_client"].auth.sign_out()

    finally:
        st.session_state.pop("auth_user", None)
        st.session_state.pop("supabase_client", None)
