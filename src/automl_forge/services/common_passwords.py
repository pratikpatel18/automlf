# shortcut: small built-in list of common passwords of 10+ chars (shorter ones fail the length
# rule anyway); swap for a larger file (e.g. a top-100k list) before a public release.
COMMON_PASSWORDS = frozenset(
    """
    1234567890 12345678910 123456789012 0123456789 0987654321 9876543210 1111111111 11111111111
    0000000000 2222222222 aaaaaaaaaa qqqqqqqqqq 1q2w3e4r5t 1q2w3e4r5t6y 1qaz2wsx3edc q1w2e3r4t5
    q1w2e3r4t5y6 qwertyuiop qwertyuiop1 qwerty1234 qwerty12345 qwerty123456 asdfghjkl1 zxcvbnm123
    qazwsxedc123 zaq12wsxcde 1234qwer!! 123456789a a123456789 1234567890a abcdefghij abcdefg123
    abc1234567 abcd123456 password01 password12 password123 password1234 password12345 passw0rd123
    p@ssword123 p@ssw0rd123 password!! iloveyou12 iloveyou123 iloveyou1234 welcome123 welcome1234
    welcome12345 letmein123 letmein1234 admin12345 admin123456 administrator changeme12
    changeme123 test123456 test1234567 football123 baseball123 superman123 monkey1234
    dragon1234 master1234 sunshine123 princess123 trustno1234 shadow1234 michael1234
    jennifer123 charlie1234 automlforge automl-forge
    """.split()
)
