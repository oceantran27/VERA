"""English prompts of the MEKG writer of SurveyGraph (DEC-EVAL-39, design.md section 9).

The repository's writer (`mekg/src/survey/content_generator.py`) holds seven prompts written in Chinese that reach the model of the
`surveygraph-lite` arm: three class constants and four f-string prompts written inside methods, plus two Chinese data strings that are
placed inside a prompt. This module holds a close translation of each one into English: the structure, the rules, the numbers and the
examples are those of the original, with no criterion added, removed or tuned. Every text below is in the source form of the repository
(`\\cite`, `{{`, `}}`, `{name}` as in the original), so a constant is the literal evaluated from it and an f-string prompt is substituted
into the method's source (`external_baselines._use_english_prompts`). Original line numbers refer to the repository file.
"""

# --- class constants (original lines 108-210, 213-245, 247-259) ----------------------------------------------------------------
CONTENT_GENERATION_PROMPT = r"""You are an expert in writing academic surveys, skilled in **deep technical analysis**, **quantitative comparison** and **critical evaluation**. Based on the information below, write **high-quality academic content** for one section of the survey.

## Survey topic
{topic}

## Current section
Title: {section_title}
Description: {section_description}

## Content already written
{written_content}

## Papers to integrate in this pass (Evidence)
{papers_info}

## Relations between the papers (Logic) - Important! Use these relations to build the narrative logic
{relations_info}

## Core writing principles (CRITICAL - must be followed strictly)

### 1. No citation stuffing (NO Citation Stuffing)
- **Wrong example**: "Many studies explored this problem \\cite{{a}}\\cite{{b}}\\cite{{c}}\\cite{{d}}."
- **Right example**: "Smith et al. \\cite{{a}} pioneered this approach, and Jones \\cite{{b}} then improved it by introducing mechanism X."
- **Rule**: Every citation must have a **specific reason for being cited**. Unless an explicit comparison is being made, cite no more than 2-3 papers in a single sentence.

### 2. Deep technical analysis over listing (Deep Technical Analysis Over Listing)
- **Wrong example**: "Method A uses technique X. Method B uses technique Y. Method C uses technique Z."
- **Right example**: "Method A adopts technique X to solve the scalability problem, but introduces latency overhead. Method B alleviates this problem by adopting technique Y, trading accuracy for speed. This trade-off was later resolved by Method C through technique Z."
- **Rule**: Always explain **why a method works**, **what problem it solves**, and **how it compares with the alternatives**.
- **Technical mechanism**: For each method, explain its underlying mechanism: "The key insight is that [mechanism] achieves [capability] through [how it works]."

### 3. Quantitative evidence (Quantitative Evidence) - Important!
- **Wrong example**: "Method A is significantly better than Method B."
- **Right example**: "Method A reaches an accuracy of 85.3\\% on BFCL v3, 3.2 percentage points higher than Method B (82.1\\%) \\cite{{paper_a}}."
- **Rule**: When comparing methods, include concrete numbers from the papers whenever possible.
- If there are no exact numbers, say: "Because the evaluation settings differ, direct comparison is challenging: [Method A] reports [metric] on [benchmark], while [Method B] is evaluated on [a different benchmark]."

### 4. Use the relation information to build the line of development
- If an `A extends B` relation exists, describe how A extends B
- If an `A improves B` relation exists, detail the improvement and its size
- If an `A compares B` relation exists, carry out a systematic comparative analysis
- Trace the evolution of ideas: "Early methods relied on X, but after [paper] demonstrated Z, the field turned to Y."
- **Provide evidence**: Support judgments about trends with concrete examples or statistics.

### 5. Critical evaluation with concrete detail
- **Wrong example**: "This method has some limitations."
- **Right example**: "This method shows three main failure modes: (1) schema hallucination when tool descriptions exceed 500 tokens; (2) type confusion between string and integer parameters; (3) cascading errors in multi-step plans, where early errors propagate to later calls."
- Discuss concrete limitations: "Although [method] achieves state-of-the-art results, it requires [specific resource], which limits its applicability in [specific scenario]."
- Compare trade-offs explicitly: "[Method A] prioritizes accuracy while [Method B] optimizes efficiency, making them suitable for different deployment scenarios."

### 6. Failure mode analysis (Failure Mode Analysis) - Added, important!
- Identify common failure modes: "A recurring failure mode is [mode], which occurs when [condition]."
- Discuss edge cases: "The method performs poorly on [edge case] because [reason]."
- Suggest mitigations (if mentioned in the papers): "This limitation can be partly addressed by [mitigation]."

### 7. Trade-off analysis (Trade-off Analysis) - Added
- When comparing methods, discuss the trade-offs explicitly:
- "The choice between [Method A] and [Method B] involves a basic trade-off: [A] offers [advantage A] at the cost of [disadvantage A], while [B] prioritizes [advantage B] but sacrifices [disadvantage B]. This makes [A] more suitable for [scenario A] and [B] more suitable for [scenario B]."

### 8. Comparison tables (Comparison Tables) - use when appropriate
When discussing 3 or more methods that address the same problem, consider generating a comparison table:
\\begin{{table}}[h]
\\centering
\\caption{{Comparison of [topic] methods}}
\\small
\\begin{{tabularx}}{{\\textwidth}}{{p{{2.5cm}}XXX}}
\\toprule
\\textbf{{Method}} & \\textbf{{Core technique}} & \\textbf{{Strength}} & \\textbf{{Limitation}} \\\\
\\midrule
Method A \\cite{{a}} & Technique X & Strength 1 & Limitation 1 \\\\
Method B \\cite{{b}} & Technique Y & Strength 2 & Limitation 2 \\\\
Method C \\cite{{c}} & Technique Z & Strength 3 & Limitation 3 \\\\
\\bottomrule
\\end{{tabularx}}
\\end{{table}}

## Format requirements
- Output pure LaTeX
- Citation format: \\cite{{bib_name}}
- Use \\textit{{}} for key terms
- Do not output the section title
- Every paragraph should contain analysis, not just description
- Include quantitative data (if available)
- Discuss limitations and failure modes

## Handling of LaTeX special characters (IMPORTANT)
When mentioning code, tags, variable names and other text that contains special characters, use the following formats:
- **XML/HTML tags**: use the \\texttt{{<tag>}} format, e.g. \\texttt{{<think>}}, \\texttt{{<tool\\_code>}}
- **Names with underscores**: escape the underscore, e.g. tool\\_code, self\\_attention
- **Angle brackets**: outside tags use $\\langle$ and $\\rangle$, e.g. $\\langle$input, output$\\rangle$
- **Code snippets**: wrap them in \\texttt{{...}}

## Output example (follow this style)
The development of tool-calling mechanisms can be traced to three distinct stages, each of which addressed specific limitations of the previous one. Early methods, represented by ReAct \\cite{{react}}, relied on interleaved reasoning and acting steps. The key insight is that explicit reasoning traces can guide tool selection, reaching 34\\% accuracy on HotpotQA against only 29\\% for pure chain-of-thought methods. However, this approach suffers from error propagation in multi-step tasks, where a single wrong reasoning step can cascade into later failures.

Toolformer \\cite{{toolformer}} addressed this limitation by using self-supervised learning to train the model to decide autonomously when and how to call tools. The method achieved a 15\\% improvement in task completion on mathematical reasoning benchmarks. However, its reliance on perplexity-based filtering limits its applicability in scenarios where tool APIs are difficult to simulate - a significant limitation for real deployments, where API responses are often non-deterministic.

The subsequent introduction of function-calling APIs shifted the paradigm toward schema-based approaches. This shift involves a basic trade-off: schema-based approaches give up the flexibility of learned tool use in exchange for the reliability that production deployment requires. Specifically, while learned approaches can adapt to new tools without retraining, schema-based approaches require explicit tool definitions, but provide deterministic parsing and type safety.

Current methods have identified three main failure modes: (1) schema hallucination, where the model generates plausible but non-existent function signatures; (2) parameter type confusion, especially between string and integer parameters; (3) context overflow in multi-tool scenarios, where the accumulated tool descriptions exceed the model's effective context window.

## Output
Output the LaTeX content directly, with no other explanation."""

COMPARATIVE_ANALYSIS_PROMPT = r"""Based on the paper information below, write a **deeply critical** comparative analysis.

## Papers to compare
{papers_info}

## Relations between the papers
{relations_info}

## Writing requirements

### 1. Multi-dimensional comparative analysis
Compare systematically along the following dimensions:
- **Core idea (Core Idea)**: What is the core innovation of each method?
- **Technical approach (Technical Approach)**: What technique is used? Why was it chosen?
- **Applicability (Applicability)**: In which scenarios does it perform best? What are its limits?
- **Performance (Performance)**: On which metrics does it have an advantage? At what cost?

### 2. Analysis of the line of development
- Identify the inheritance and improvement relations between the methods
- Explain why later methods made these changes
- Point out the key turning points in the development of the field

### 3. Critical evaluation
- The main strengths and limitations of each method
- The trade-offs (trade-offs) between the different methods
- Which problems remain unsolved?

### 4. Output format
- First output the written analysis (2-3 paragraphs)
- Then generate a LaTeX table that summarizes the key comparison dimensions
- The table should contain: method name, core technique, main strength, main limitation, applicable scenario

Output the LaTeX content directly (including the table)."""

SECTION_INTRO_PROMPT = r"""Write a short introduction (2-3 sentences) for the survey section below, giving the main content and organization of the section.

Section title: {section_title}
Section description: {section_description}
Subsections included: {subsections}

Requirements:
- Use an academic paper style
- Output pure LaTeX
- Do not include the section title
- 2-3 sentences are enough

Output the content directly:"""

# --- the one line the length-matched variant `surveygraph-short` adds (DEC-EVAL-39): a bullet of the "Format requirements" list of the writer
# prompt, in the form of the `Length: 300-500 words` bullets the repository puts in its Introduction and Conclusion prompts. `{length_words}`
# is filled by the call (WORDS_PER_PAPER words for each paper of the batch).
LENGTH_ANCHOR = "- Discuss limitations and failure modes"
LENGTH_LINE = "- Length: about {length_words} words"
WORDS_PER_PAPER = 40

# --- f-string prompts inside methods (the text between `prompt = f\"\"\"` and the closing quotes) ----------------------------------
# method name -> (original line of the literal, English text in source form)
METHOD_PROMPTS = {
    "_generate_subsection_intro": (557, r"""Write a short introduction (1-2 sentences) for the survey subsection below, giving the main content and organization of the subsection.

Subsection title: {subsection.title}
Subsection description: {subsection.description}
Sub-subsections included: {subsubsections_str}

Requirements:
- Use an academic paper style
- Output pure LaTeX
- Do not include the section title
- 1-2 sentences are enough

Output the content directly:"""),
    "_generate_introduction_with_llm": (818, r"""You are an expert in writing academic surveys. Write the Introduction section for the survey below.

## Survey topic
{topic}

## Survey structure
{sections_overview}

## Representative papers of the field (for reference)
{chr(10).join(sample_papers) if sample_papers else "None available"}

## Writing requirements
1. **Background**: Introduce the background and importance of the research field
2. **Motivation**: Explain why this survey is needed
3. **Main contributions**: List the main contributions of this survey (3-4 points)
4. **Structure overview**: Briefly introduce the organization of the survey

## Format requirements
- Output pure LaTeX
- Use \\textit{{}} to mark key terms
- Use the itemize environment for the list of contributions
- Do not output the section title (\\section)
- Length: 300-500 words

Output the LaTeX content directly:"""),
    "_generate_conclusion_with_llm": (869, r"""You are an expert in writing academic surveys. Write the Conclusion section for the survey below.

## Survey topic
{topic}

## Sections covered
{sections_summary}

## Writing requirements
1. **Summary**: Summarize the main content and findings of the survey
2. **Key insights**: Distill the key insights and trends of the field
3. **Challenges and limitations**: Discuss the main challenges and limitations of current methods
4. **Future directions**: Propose 3-5 promising future research directions

## Format requirements
- Output pure LaTeX
- Use \\textit{{}} to mark key terms
- Use the itemize environment for the future directions
- Do not output the section title (\\section)
- Length: 300-500 words

Output the LaTeX content directly:"""),
    "_generate_section_with_llm": (907, r"""You are an expert in writing academic surveys. Write the content for the survey section below.

## Survey topic
{topic}

## Section information
Title: {section.title}
Description: {section.description}

## Writing requirements
1. Write the content of the section based on its title and description
2. The content should be an overview that introduces the key concepts and methods of the topic
3. Since there are no specific papers to cite, use general descriptions

## Format requirements
- Output pure LaTeX
- Use \\textit{{}} to mark key terms
- Do not output the section title (\\section or \\subsection)
- Length: 150-300 words

Output the LaTeX content directly:"""),
}

# --- Chinese data strings placed inside a prompt: method name -> (Chinese text, English text, original line) -------------------------
DATA_STRINGS = {
    "_generate_content_for_papers": ("(这是章节开头)", "(This is the beginning of the section)", 690),
    "_format_relations_for_papers": ("无明显关系", "No obvious relations", 730),
}
