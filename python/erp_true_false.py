from preprocess import load_subject, task2_erp

folder, markers, data, fixed = load_subject(default="24")
task2_erp(folder, markers, data, fixed)
