<?xml version="1.0" encoding="UTF-8"?>
<xsl:stylesheet version="1.0"
    xmlns:xsl="http://www.w3.org/1999/XSL/Transform">

  <!-- Root template -->
  <xsl:template match="/">
    <html>
      <head>
        <title>HAR Activities Report</title>
        <style>
          body { font-family: Arial, sans-serif; margin: 20px; }
          h2 { color: #2E8B57; }
          table { border-collapse: collapse; width: 90%; margin-bottom: 30px; }
          th, td { border: 1px solid #999; padding: 6px 12px; text-align: left; }
          th { background-color: #f2f2f2; }
        </style>
      </head>
      <body>
        <h1>HAR Activities Report</h1>

        <!-- 1. All Activities -->
        <xsl:apply-templates select="Results/AllActivities"/>

        <!-- 2. High Confidence Activities -->
        <xsl:apply-templates select="Results/HighConfidenceActivities"/>

        <!-- 3. Accelerometer Readings -->
        <xsl:apply-templates select="Results/AccelerometerReadings"/>

        <!-- 4. Gyroscope Readings -->
        <xsl:apply-templates select="Results/GyroscopeReadings"/>

        <!-- 5. Activity Names -->
        <xsl:apply-templates select="Results/ActivityNames"/>
      </body>
    </html>
  </xsl:template>

  <!-- Template for Activities -->
  <xsl:template match="AllActivities | HighConfidenceActivities">
    <h2>
      <xsl:value-of select="name()"/>
    </h2>
    <table>
      <tr>
        <th>ID</th>
        <th>Name</th>
        <th>Accelerometer (x,y,z)</th>
        <th>Gyroscope (x,y,z)</th>
        <th>Prediction</th>
        <th>Confidence</th>
      </tr>
      <xsl:for-each select="Activity">
        <tr>
          <td><xsl:value-of select="@id"/></td>
          <td><xsl:value-of select="Name"/></td>
          <td>
            <xsl:value-of select="concat(SensorData/Accelerometer/@x, ', ', SensorData/Accelerometer/@y, ', ', SensorData/Accelerometer/@z)"/>
          </td>
          <td>
            <xsl:value-of select="concat(SensorData/Gyroscope/@x, ', ', SensorData/Gyroscope/@y, ', ', SensorData/Gyroscope/@z)"/>
          </td>
          <td><xsl:value-of select="Prediction"/></td>
          <td><xsl:value-of select="Prediction/@confidence"/></td>
        </tr>
      </xsl:for-each>
    </table>
  </xsl:template>

  <!-- Template for Accelerometer -->
  <xsl:template match="AccelerometerReadings">
    <h2>Accelerometer Readings</h2>
    <table>
      <tr><th>x</th><th>y</th><th>z</th></tr>
      <xsl:for-each select="Accelerometer">
        <tr>
          <td><xsl:value-of select="@x"/></td>
          <td><xsl:value-of select="@y"/></td>
          <td><xsl:value-of select="@z"/></td>
        </tr>
      </xsl:for-each>
    </table>
  </xsl:template>

  <!-- Template for Gyroscope -->
  <xsl:template match="GyroscopeReadings">
    <h2>Gyroscope Readings</h2>
    <table>
      <tr><th>x</th><th>y</th><th>z</th></tr>
      <xsl:for-each select="Gyroscope">
        <tr>
          <td><xsl:value-of select="@x"/></td>
          <td><xsl:value-of select="@y"/></td>
          <td><xsl:value-of select="@z"/></td>
        </tr>
      </xsl:for-each>
    </table>
  </xsl:template>

  <!-- Template for Activity Names -->
  <xsl:template match="ActivityNames">
    <h2>Activity Names</h2>
    <ul>
      <xsl:for-each select="Name">
        <li><xsl:value-of select="."/></li>
      </xsl:for-each>
    </ul>
  </xsl:template>

</xsl:stylesheet>