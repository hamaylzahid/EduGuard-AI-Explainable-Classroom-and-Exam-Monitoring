"""
Seed data for RAGKnowledgeDocument, transcribed from the supplied
"Source-Grounded Policy Pack for the EduGuard FYP" (v1.0).

This is the ONLY authoritative policy content the RAG layer may cite as IUB
policy. It must never be supplemented with general internet knowledge.
Each entry mirrors the metadata schema mandated in that document (§15) and
carries its status label (§3) unchanged.
"""
from __future__ import annotations

KNOWLEDGE_BASE_SEED = [
    {
        "source_id": "SRC-IUB-01",
        "title": "IUB Rules & Regulations — Admission Regulations 2015",
        "status": "SOURCE_SCOPED",
        "scope": "Admission / attendance eligibility for examinations",
        "url": "https://iub.edu.pk/admission-regulations",
        "year": 2015,
        "content": (
            "Admission to Bachelor/Master classes is governed by IUB's stated "
            "admission regulations. Applicants must provide correct/genuine "
            "information; false statements may lead to cancellation of "
            "candidature/admission and potentially legal/criminal action. "
            "Students in annual or semester systems with less than 80% "
            "attendance in a course are not allowed to appear in the "
            "examination of that course, subject to the detailed wording of "
            "the regulation. EduGuard use: supports explanations about formal "
            "attendance/examination eligibility rules only when applicable; "
            "must NOT be generalized as the consequence for every examination "
            "violation."
        ),
    },
    {
        "source_id": "SRC-IUB-02",
        "title": "IUB Examination Division",
        "status": "AUTHORITATIVE",
        "scope": "Examination administration (institutional context)",
        "url": "https://www.iub.edu.pk/examination-division",
        "year": None,
        "content": (
            "The Examination Division conducts examinations for in-campus and "
            "external students, operating in accordance with university rules "
            "and regulations. It is the authoritative institutional route for "
            "examination administration and examination-rule context."
        ),
    },
    {
        "source_id": "SRC-IUB-03",
        "title": "IUB Directorate of Student Affairs",
        "status": "AUTHORITATIVE",
        "scope": "Discipline/student-affairs institutional routing",
        "url": "https://www.iub.edu.pk/index.php/directorate-of-student-affairs",
        "year": None,
        "content": (
            "The Directorate of Student Affairs supports a positive learning "
            "environment and student development, and maintains a "
            "Discipline Rules / SOPs section. The Director of Student Affairs "
            "is the ex-officio member/secretary of the Disciplinary "
            "Committee. This establishes the institutional route for "
            "student-affairs/discipline context; a specific discipline rule "
            "not found in an authoritative document must never be invented."
        ),
    },
    {
        "source_id": "SRC-IUB-04",
        "title": "IUB Discipline Committee",
        "status": "AUTHORITATIVE",
        "scope": "Disciplinary governance",
        "url": "https://iub.edu.pk/the-discipline-committee",
        "year": None,
        "content": (
            "IUB's Discipline Committee includes a VC-nominated chair, "
            "nominated teachers, a Syndicate-nominated member, the Director "
            "Students Affairs as Member/Secretary, the Senior Warden, and "
            "student representation. Its functions include proposing "
            "regulations to the Academic Council on student conduct and "
            "breaches of discipline. RAG must not fabricate a disciplinary "
            "procedure beyond what this source establishes."
        ),
    },
    {
        "source_id": "SRC-IUB-05",
        "title": "IUB Academic Council",
        "status": "AUTHORITATIVE",
        "scope": "Academic/examination governance",
        "url": "https://www.iub.edu.pk/the-academic-council",
        "year": None,
        "content": (
            "The Academic Council, subject to the Act and Statutes, lays "
            "down standards of instruction/research/examinations, regulates "
            "conduct of examinations, regulates admission to courses and "
            "examinations, and regulates student conduct and discipline via "
            "formal governance. Examination/discipline rules come from this "
            "formal governance process, not from an LLM's assumptions."
        ),
    },
    {
        "source_id": "SRC-IUB-06",
        "title": "IUB Plagiarism Page",
        "status": "AUTHORITATIVE",
        "scope": "Plagiarism (not general examination cheating)",
        "url": "https://www.iub.edu.pk/plagiarism",
        "year": None,
        "content": (
            "IUB provides access to the HEC Plagiarism Policy and related "
            "resources, describing plagiarism as requiring awareness, "
            "defined forms, investigation, proportional punitive action, and "
            "safeguards against false/spurious complaints. Must not be "
            "equated with all forms of examination cheating."
        ),
    },
    {
        "source_id": "SRC-IUB-07",
        "title": "HEC Plagiarism Policy (hosted by IUB)",
        "status": "AUTHORITATIVE",
        "scope": "Plagiarism / research-writing context only",
        "url": "https://www.iub.edu.pk/uploads/1823/1668144994-plagiarism-policy.pdf",
        "year": None,
        "content": (
            "Informs students, teachers, researchers and staff about "
            "plagiarism and how to avoid it; describes institutional "
            "responsibility to educate about implications and punishments "
            "following due investigation. Use only for plagiarism/research-"
            "writing contexts, not as an examination-room cheating policy "
            "unless another applicable source explicitly connects the rule."
        ),
    },
    {
        "source_id": "SRC-IUB-08",
        "title": "IUB Research Integrity",
        "status": "AUTHORITATIVE",
        "scope": "Research misconduct context only",
        "url": "https://www.iub.edu.pk/index.php/research-centers",
        "year": None,
        "content": (
            "Faculty, staff and students engaged in research must adhere to "
            "high standards of ethics/research integrity. Research "
            "misconduct (fabrication, falsification, plagiarism, other "
            "wrongdoing) is unacceptable and grounds for disciplinary "
            "action. Relevant to research-integrity explanations only, not "
            "automatically to examination-room behavior."
        ),
    },
    {
        "source_id": "SRC-IUB-09",
        "title": "IUB M.Phil/MS/LLM/MSc(Hons)/MBA Academic Regulations 2015",
        "status": "SOURCE_SCOPED",
        "scope": "M.Phil/MS/LLM/MSc(Hons)/MBA programs only — NOT universal",
        "url": "https://www.iub.edu.pk/uploads/1823/web/regulations-for-mphilmsllmmsc-honsmba-academic-programs-2015.pdf",
        "year": 2015,
        "content": (
            "A departmental examination committee is empowered to act "
            "against malpractice/misconduct during examinations, including: "
            "cheating during an examination, seeking help from others during "
            "an examination, misconduct during an examination, "
            "boycott/provocation to boycott, and other misconduct or "
            "malpractice. Penalties for these categories exist in this "
            "regulation's specific context. CRITICAL SCOPE WARNING: these "
            "penalty values must NOT be generalized to all IUB students, all "
            "current examinations, or EduGuard events — the source scope "
            "must be displayed before any penalty is mentioned."
        ),
    },
    {
        "source_id": "SRC-IUB-10",
        "title": "IUB PhD Regulations (2007, revised 2015)",
        "status": "SOURCE_SCOPED",
        "scope": "PhD program only — NOT universal",
        "url": "https://www.iub.edu.pk/uploads/1823/web/regulations-for-award-of-the-degree-of-doctor-of-philosophy-phd-under-semester-system-2007-revised-in-2015-1.pdf",
        "year": 2015,
        "content": (
            "Contains an examination committee mechanism and examples of "
            "examination malpractice/misconduct with penalties in the "
            "specific PhD regulatory context. Do not use these penalties as "
            "universal IUB penalties."
        ),
    },
    {
        "source_id": "SRC-CLASS-01",
        "title": "Classroom Rule: Mobile Phone Use During Lectures",
        "status": "CLASSROOM_RULE",
        "scope": "Classroom / lecture sessions only (not examinations)",
        "url": None,
        "year": None,
        "content": (
            "Using a mobile phone during a lecture is prohibited in class. "
            "When EduGuard detects a mobile phone being used in a classroom "
            "session, the teacher can retrieve this rule as the applicable "
            "policy. A detection is a review signal only: the teacher decides "
            "whether the rule was broken and what follows. This rule applies "
            "to classroom sessions and must NOT be applied to examinations or "
            "cited as an IUB regulation or penalty."
        ),
    },
]
