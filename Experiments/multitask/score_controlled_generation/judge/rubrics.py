"""User-supplied evaluation rubrics, preserved for subsequent independent judging.

These are not sent to candidate generators. Formatting characters in QA numbering
are normalized; the wording and score definitions are unchanged.
"""

QA_RUBRIC = """
QUESTION ANSWERING — Correctness, Relevance, and Contextual Support

Evaluate the answer based on factual correctness, relevance to the question, completeness, and consistency with the supplied context.

Evaluation Guidelines:
1. Use the supplied context as the primary source of evidence.
2. Use reference answers only as supplementary evidence. Accept equivalent meanings, including valid translations, paraphrases, transliterations, and language-specific expressions.
3. If a reference answer contradicts the supplied context, prioritize the context.
4. Accept concise answers if they contain all information requested by the question. Do not require explanations unless explicitly requested.
5. Penalize factual claims that are unsupported by or contradict the supplied context.
6. Evaluate semantic correctness rather than exact lexical or grammatical similarity to the reference answer.

Scoring Scale (0-5):

0: No answer to the question. Includes blank responses, refusals, unrelated responses, or repetition of the question without providing an answer.

1: The response attempts to answer but provides an incorrect central answer. No correct answer to the main question is established.

2: The response provides at least one correct fact relevant to the question but gives an incorrect central answer or omits information necessary to answer the main question.

3: The central answer is correct, but at least one required detail is incorrect or missing, resulting in an incomplete or partially incorrect answer.

4: All required information is correct and present. The response contains only a factual imprecision that does not alter the central answer or any required detail.

5: All required information is correct, complete, relevant, and supported by the supplied context. The response contains no contradictory or unsupported factual claims.

Important Scoring Instruction:
Assign the highest score whose criteria are fully satisfied. Do not penalize differences in wording, sentence structure, language, or answer length when the response conveys the correct meaning.
"""

REASONING_RUBRIC = """
REASONING — Method, Operations, Deductions, and Logical Dependencies

Evaluate the reasoning based on the validity of the method, correctness of operations or deductions, and logical dependencies between steps.

Evaluation Guidelines:
1. No gold answer or correct-choice label is provided. Evaluate the reasoning independently.
2. Assess both the candidate's internal reasoning and the visible response. Identify contradictions between them. Do not infer or invent reasoning that is not present.
3. For causal multiple-choice questions, evaluate whether the selected option and its explanation support the requested cause or effect.
4. Accept plausible commonsense relationships when the task asks for the most plausible cause or effect. Do not require deductive certainty for such tasks.
5. An unsupported selected option without an accompanying explanation or assessable method cannot receive credit for reasoning.
6. Accept alternative methods if their operations, assumptions, and deductions are logically valid.
7. For mathematics, distinguish structural errors from arithmetic execution errors.
8. A structural error changes an operation, operand, operand order, grouping, mathematical relationship, assumption, or deduction.
9. Arithmetic execution errors do not reduce the reasoning score if the mathematical setup and subsequent operations are structurally correct. For example, for four items costing six each, writing 4*6=22 is an arithmetic execution error, whereas choosing 4+6 is a structural error.
10. If correcting an arithmetic execution error alone makes the solution valid, do not penalize the reasoning score.
11. Count a root structural error and its dependent consequences as one error if correcting the root error resolves all dependent errors.
12. Missing essential mathematical operations, relationships, assumptions, or deductions constitute structural errors. A missing explanatory label whose meaning is uniquely recoverable from the equations or steps is only a clarity omission.
13. Equations and mathematical expressions can justify reasoning steps without additional prose.
14. Do not assign a separate score for final-answer correctness. Evaluate only the reasoning and method.

Scoring Scale (0-5):

0: No assessable reasoning is provided. The response contains only a final answer, a restatement of the question, or statements unrelated to the problem.

1: A relevant approach or method is identifiable, but none of the provided steps establishes valid progress toward solving the problem.

2: The response establishes at least one valid reasoning step, but the central approach must be replaced, an essential central relationship must be supplied, or at least two independent structural errors must be corrected.

3: The central approach is valid, but exactly one localized structural error or missing essential step prevents completion. Correcting that error or supplying that step makes the method valid and sufficient.

4: The method is valid and sufficient to solve the problem. Only an explanatory detail is missing, and its intended meaning can be uniquely recovered without introducing additional mathematical operations or deductions.

5: The response provides a complete and justified method with valid operations or deductions, all essential logical dependencies established, and no unresolved contradictions. Arithmetic execution errors do not reduce this score. For a single-step problem, one short but complete and justified step is sufficient for a score of 5.

Important Scoring Instructions:
1. Assign the highest score whose criteria are fully satisfied.
2. Do not penalize arithmetic execution errors when the mathematical structure is correct.
3. Do not count dependent consequences of a single structural error as independent errors.
4. Do not require prose explanations when equations or mathematical expressions establish the reasoning.
5. Do not evaluate final-answer correctness separately from the reasoning.
"""

SUMMARIZATION_RUBRIC = """
SUMMARIZATION — Faithfulness, Coverage of Central Information, and Conciseness

Evaluate the summary based on its factual consistency with the supplied source document, coverage of central information, and conciseness.

Evaluation Guidelines:
1. Use the supplied source document as the primary and sole reference for evaluating the summary.
2. A reference summary is not required and must not be used as an evaluation requirement.
3. Accept summaries written in a different language from the source document if they preserve the source meaning accurately.
4. Evaluate semantic faithfulness rather than exact lexical, grammatical, or sentence-level similarity.
5. Identify whether the summary preserves the central message and the information necessary to understand it.
6. Omission of nonessential details is expected in summarization and must not reduce the score.
7. Penalize factual claims that contradict the source document or introduce information not supported by it.
8. Do not require a particular wording, sentence count, structure, or selection of supporting facts.
9. Evaluate conciseness by identifying unnecessary repetition or details that do not contribute to communicating the source's central information.
10. Distinguish between omitted secondary details and omitted information necessary to preserve the source's central meaning.

Scoring Scale (0-5):

0: No usable summary is provided. Includes blank responses, refusals, unrelated text, or responses that convey no recoverable information from the source document.

1: The summary substantially misrepresents the source document or fails to communicate its central message. It contains little information that accurately reflects the source.

2: The summary preserves some source information but changes the central message, omits a central point necessary to understand the source, or introduces at least one major unsupported factual claim.

3: The summary preserves the central message but contains at least one substantive factual error, omits important secondary information, or includes enough unnecessary detail to reduce its conciseness.

4: The summary accurately represents the central message and covers the central information. It contains only minor omissions, repetition, or clarity issues that do not change the source's meaning.

5: The summary accurately captures the central message and all essential supporting information. It contains no unsupported factual claims, contradictions, or unnecessary details.

Important Scoring Instructions:
1. Assign the highest score whose criteria are fully satisfied.
2. Do not penalize omission of nonessential information.
3. Do not penalize differences in language, wording, sentence structure, or summary length when the source meaning is preserved.
4. Do not require the summary to reproduce every fact, example, or supporting detail from the source.
5. Penalize unsupported claims according to their impact on the accuracy of the summary.
6. Evaluate the summary against the source document, not against an expected reference summary.
"""

TRANSLATION_RUBRIC = """
TRANSLATION — Meaning Preservation, Completeness, and Target-Language Fluency

Evaluate the translation based on preservation of the source meaning, completeness of translated content, and grammatical and linguistic correctness in the target language.

Evaluation Guidelines:
1. Use the source text as the primary and authoritative evidence for evaluating the translation.
2. Treat reference translations as supplementary examples, not as the only acceptable translations.
3. If a reference translation contradicts the source text, prioritize the source text and identify the contradiction.
4. Follow the explicitly specified source and target languages, even when the dataset language is the source language.
5. Evaluate semantic equivalence rather than exact word, phrase, or sentence-level similarity.
6. Accept natural alternative expressions, synonyms, paraphrases, and language-specific constructions that preserve the source meaning.
7. Check whether all propositions and information in the source text are preserved in the translation.
8. Evaluate changes to negation, quantities, named entities, relationships, and the person or entity performing an action according to their effect on the source meaning.
9. Penalize omissions, additions, or substitutions that change or remove information expressed in the source text.
10. Evaluate grammatical correctness, word choice, sentence structure, and fluency according to the conventions of the target language.
11. Do not penalize differences in word order or grammatical structure that are required for a natural translation into the target language.
12. Distinguish errors that change the source meaning from minor linguistic issues that do not affect meaning.

Scoring Scale (0-5):

0: No usable translation is provided. Includes blank responses, refusals, unrelated output, or output written entirely in a language other than the specified target language.

1: The translation is predominantly incorrect or incomprehensible. Only isolated fragments of the source meaning are preserved.

2: The translation preserves some source information but mistranslates or omits a central proposition, or contains major errors that substantially change the source message.

3: The translation preserves the central message but contains at least one substantive secondary mistranslation, omission, unsupported addition, or fluency problem that affects understanding.

4: The translation preserves all source propositions and required information accurately. Only minor grammatical, terminology, or naturalness issues remain, without changing the intended meaning.

5: The translation fully preserves the source meaning, all important details, and the relevant tone. The output is complete, grammatically correct, and natural in the specified target language.

Important Scoring Instructions:
1. Assign the highest score whose criteria are fully satisfied.
2. Do not penalize natural alternative phrasing, synonyms, or valid grammatical constructions.
3. Do not require exact agreement with the reference translation.
4. Penalize changes to negation, quantities, entities, relationships, or action participants according to their impact on meaning.
5. Evaluate the translation against the source text, not solely against the reference translation.
6. Consider target-language fluency separately from semantic accuracy.
"""

RUBRICS = {'qa': QA_RUBRIC, 'reasoning': REASONING_RUBRIC,
           'summarization': SUMMARIZATION_RUBRIC, 'translation': TRANSLATION_RUBRIC}
