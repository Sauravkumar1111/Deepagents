import streamlit as st
from job_res import job_application_agent  # import your deep agent
import os

st.set_page_config(page_title="Job Application Assistant", layout="wide")

st.title("💼 Job Application Assistant (Deep Agent)")
st.write("Find jobs, filter them, and auto-generate tailored cover letters!")

# ---- User Input Form ----
with st.form("job_form"):
    role = st.text_input("Job Role", "Data Scientist")
    location = st.text_input("Location", "Bangalore")
    job_type = st.selectbox("Job Type", ["remote", "hybrid", "onsite"])
    skills = st.text_area("Your Skills", "Python, Machine Learning, SQL")
    experience = st.number_input("Years of Experience", min_value=0, value=4)
    salary = st.text_input("Salary Expectation", "18-22 LPA")
    
    submitted = st.form_submit_button("🔎 Search Jobs")

# ---- Run Agent ----
if submitted:
    st.info("Running the Job Application Assistant... Please wait ⏳")

    query = f"{role} jobs in {location} {job_type}"
    user_message = (
        f"Find me {query} and generate cover letters for me. "
        f"My skills: {skills}, {experience} years of experience. "
        f"Salary expectation: {salary}."
    )

    # Run agent
    response = job_application_agent.invoke({"messages": [("user", user_message)]})

    # ---- Display Steps ----
    st.subheader("📝 Agent Steps")
    for msg in response["messages"]:
        role = msg.type if hasattr(msg, "type") else "assistant"
        content = msg.content if hasattr(msg, "content") else str(msg)
        with st.expander(f"{role.capitalize()} message"):
            st.markdown(content)

    # ---- Final Answer ----
    st.subheader("📄 Final Summary")
    st.markdown(response["messages"][-1].content)

    # ---- Show Saved Files ----

    st.subheader("📂 Generated Files")
    for filename in ["jobs_list.md", "shortlisted_jobs.md"]:
        if os.path.exists(filename):
            with open(filename, "r", encoding="utf-8") as f:
                content = f.read()
            with st.expander(f"View {filename}"):
                st.markdown(content)
            st.download_button(
                label=f"Download {filename}",
                data=content,
                file_name=filename,
                mime="text/markdown",
            )

    # Cover letters
    for file in os.listdir("."):
        if file.startswith("cover_letter_") and file.endswith(".md"):
            with open(file, "r", encoding="utf-8") as f:
                letter = f.read()
            with st.expander(f"View {file}"):
                st.markdown(letter)
            st.download_button(
                label=f"Download {file}",
                data=letter,
                file_name=file,
                mime="text/markdown",
            )
