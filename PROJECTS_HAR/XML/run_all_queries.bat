@echo off
REM ==============================
REM Run all XQuery and XPath queries with Saxon-HE
REM ==============================

REM Path to Saxon-HE jar
set SAXON_JAR="C:\Program Files\SaxonHE12-9J\saxon-he-12.9.jar"

REM XML project folder
set XML_FOLDER="C:\Users\kphvj\.vscode\Programs\PROJECTS_HAR\XML"

REM Ensure results folder exists
if not exist %XML_FOLDER%\results mkdir %XML_FOLDER%\results

echo Running XQuery queries...

java -cp %SAXON_JAR% net.sf.saxon.Query %XML_FOLDER%\queries\getActivities.xq > %XML_FOLDER%\results\activities.xml
java -cp %SAXON_JAR% net.sf.saxon.Query %XML_FOLDER%\queries\getHighConfidence.xq > %XML_FOLDER%\results\highConfidence.xml
java -cp %SAXON_JAR% net.sf.saxon.Query %XML_FOLDER%\queries\getAccelerometer.xq > %XML_FOLDER%\results\accelerometer.xml
java -cp %SAXON_JAR% net.sf.saxon.Query %XML_FOLDER%\queries\getGyroscope.xq > %XML_FOLDER%\results\gyroscope.xml
java -cp %SAXON_JAR% net.sf.saxon.Query %XML_FOLDER%\queries\getNames.xq > %XML_FOLDER%\results\names.xml

echo Running XPath queries...

java -cp %SAXON_JAR% net.sf.saxon.Query %XML_FOLDER%\queries\xpath_getActivities.xq > %XML_FOLDER%\results\xpath_activities.xml
java -cp %SAXON_JAR% net.sf.saxon.Query %XML_FOLDER%\queries\xpath_getHighConfidence.xq > %XML_FOLDER%\results\xpath_highConfidence.xml
java -cp %SAXON_JAR% net.sf.saxon.Query %XML_FOLDER%\queries\xpath_getAccelerometer.xq > %XML_FOLDER%\results\xpath_accelerometer.xml
java -cp %SAXON_JAR% net.sf.saxon.Query %XML_FOLDER%\queries\xpath_getGyroscope.xq > %XML_FOLDER%\results\xpath_gyroscope.xml
java -cp %SAXON_JAR% net.sf.saxon.Query %XML_FOLDER%\queries\xpath_getNames.xq > %XML_FOLDER%\results\xpath_names.xml

echo.
echo All queries completed. Check the results folder.
pause