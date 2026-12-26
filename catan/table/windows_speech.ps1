# Reads one JSON object per line and answers with one. Uses only the recogniser that is part of Windows, offline.
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding $false
function Send-Line($value) { [Console]::Out.WriteLine((ConvertTo-Json -Compress $value)); [Console]::Out.Flush() }
# Windows often drops a sentence at the very end although its running guess was right, so keep that guess.
$source = @'
using System.Collections.Generic;
using System.IO;
using System.Speech.AudioFormat;
using System.Speech.Recognition;
public class Ear {
    readonly SpeechRecognitionEngine engine;
    RecognitionResult guess;
    public Ear(SpeechRecognitionEngine e) { engine = e; e.SpeechHypothesized += (s, a) => guess = a.Result; }
    public object[] Hear(byte[] sound) {
        var words = new List<string>();
        float sure = 1;
        bool final = true;
        engine.SetInputToAudioStream(new MemoryStream(sound), new SpeechAudioFormatInfo(16000, AudioBitsPerSample.Sixteen, AudioChannel.Mono));
        for (int i = 0; i < 4; i++) {
            guess = null;
            RecognitionResult result = engine.Recognize();
            if (result == null) {
                engine.SetInputToNull();  // The last guess arrives by now.
                if (guess != null) { words.Add(guess.Text); sure = System.Math.Min(sure, guess.Confidence); final = false; }
                break;
            }
            words.Add(result.Text);
            sure = System.Math.Min(sure, result.Confidence);
        }
        engine.SetInputToNull();
        return new object[] { string.Join(" , ", words), words.Count > 0 ? sure : 0f, final };
    }
}
'@
try {
    Add-Type -AssemblyName System.Speech
    Add-Type -TypeDefinition $source -ReferencedAssemblies System.Speech
    $engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine ([System.Globalization.CultureInfo]'en-US')
    $ear = New-Object Ear $engine
} catch {
    Send-Line @{ ready = $false; error = 'No English speech recogniser is installed in Windows' }
    exit
}

# The grammar is a set of sentence patterns. In them, <name> is another pattern, (a|b) a choice and [a] optional.
$patterns = @{
    number = 'two|three|four|five|six|seven|eight|nine|ten|eleven|twelve'
    die = 'one|two|three|four|five|six'
    card = 'wood|brick|sheep|wheat|ore|lumber|clay|wool|grain|bricks'
    count = 'a|an|one|two|three|four|some|my|your|any'
    cards = '[<count>] <card>'
    list = '<cards> [and <cards>]'
    roll = '[okay] [(I rolled|I got|rolled|that''s|it''s|and it''s|so)] [(a|an)] <number>|<die> (and|plus) [a] <die> [(makes|so|is|that''s)] [a] <number>|double (ones|twos|threes|fours|fives|sixes)|snake eyes'
    ask = '(anyone got|anybody got|anybody have|does anyone have|does anybody have|who''s got|who has|I need|I want|I''m looking for|looking for|can I get|can I have)'
    give = '(for|I have|I''ve got|I can give|I can give you|I''ll give|I''ll give you|and I can give|and I''ll give you)'
    offer = '<ask> <list> [<give> <list>]|[<who>] [(I''ll give you|I''ll trade|trade|trading|how about|would you take|do you want)] <list> for <list>|[<who>] do you have <list>'
    reply = 'deal|okay deal|yes|yeah|yes please|sure|sounds good|I''ll take it|I''ll do it|no|no thanks|no thank you|nope|nah|no way|no deal|I''ll pass|not now|only for <list>|make it <list>'
    trade = 'I (gave|give) <who> <list> for <list>|<who> (gave|gives) me <list> for <list>|I (traded|swapped) <list> for <list> with <who>|I (traded|swapped) <list> with <who> for <list>'
    bank = '[I (trade|traded)] <list> for <list> (from|with|at) (the bank|the port|my port|the harbor)|[I use my port] (four|three|two) <card> [to the bank] for <list>|bank trade <list> for <list>|(four|three|two) for one <card> for <card>'
    build = '[(I build|I''m building|I''ll build|building|build|I put|placing)] (a|another|one more|two|my) (road|roads|settlement|city) [here]|road|settlement|city|upgrading to a city'
    buy = '[(I buy|I''m buying|I''ll buy|buy|buying)] (a|one|two) (development card|dev card|development cards|dev cards)'
    play = '[(I play|I''m playing|I''ll play|playing)] (a knight|knight|my knight|road building|year of plenty|monopoly)|year of plenty <list>|monopoly on <card>|monopoly <card>'
    spot = '(the desert|the <number>|the <card>|the <number> <card>)'
    robber = '[(I put|I move|I''m moving|moving|move)] [the] robber (on|to|goes on|goes to) <spot> [(stealing|steal|and steal|and I steal) from <who>]|[(I''m|I)] (stealing|steal|take one) from <who>'
    drop = '[I] (discard|I''m discarding|discarding|lose|throw away) (<list>|<number> cards)'
    done = 'I''m done|done|end turn|end my turn|your turn|your go|next|I pass|pass|that''s it|that''s my turn|you''re up|<who> your turn'
    move = '<roll>|<offer>|<reply>|<trade>|<bank>|<build>|<buy>|<play>|<robber>|<drop>|<done>'
}
function New-Rules([string[]]$names) {
    # Write the patterns as the XML grammar format that Windows reads.
    $all = $patterns.Clone()
    $all['who'] = $(if ($names) { $names -join '|' } else { 'you' })
    $body = foreach ($key in $all.Keys) {
        $text = [Security.SecurityElement]::Escape($all[$key]).Replace('&apos;', "'")
        $text = [regex]::Replace($text, '&lt;(\w+)&gt;', '<ruleref uri="#$1"/>')
        $text = $text.Replace('[', '<item repeat="0-1"><one-of><item>').Replace(']', '</item></one-of></item>')
        $text = $text.Replace('(', '<one-of><item>').Replace(')', '</item></one-of>').Replace('|', '</item><item>')
        "<rule id=`"$key`"><one-of><item>$text</item></one-of></rule>"
    }
    '<grammar version="1.0" xml:lang="en-US" root="talk" xmlns="http://www.w3.org/2001/06/grammar">' +
    '<rule id="talk" scope="public"><ruleref uri="#move"/><item repeat="0-2"><item repeat="0-1"><one-of><item>and</item><item>then</item><item>and then</item></one-of></item><ruleref uri="#move"/></item></rule>' +
    ($body -join '') + '</grammar>'
}
function Set-Words([string[]]$names) {
    $engine.UnloadAllGrammars()
    $rules = New-Object System.Speech.Recognition.SrgsGrammar.SrgsDocument ([System.Xml.XmlReader]::Create((New-Object System.IO.StringReader (New-Rules $names))))
    $grammar = New-Object System.Speech.Recognition.Grammar $rules
    $grammar.Name = 'table'
    $engine.LoadGrammar($grammar)
}
Set-Words @()
Send-Line @{ ready = $true }
while ($null -ne ($line = [Console]::In.ReadLine())) {
    try {
        $message = ConvertFrom-Json $line
        if ($null -ne $message.names) {
            Set-Words @($message.names)
            Send-Line @{ ok = $true }
            continue
        }
        $bytes = [Convert]::FromBase64String($message.audio)
        $quiet = New-Object byte[] 16000
        $found = $ear.Hear([byte[]]($quiet + $bytes + $quiet))
        Send-Line @{ text = $found[0]; confidence = [Math]::Round($found[1], 3); final = $found[2] }
    } catch {
        $engine.SetInputToNull()
        Send-Line @{ text = ''; confidence = 0; error = "$_" }
    }
}
