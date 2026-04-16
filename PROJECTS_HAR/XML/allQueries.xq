xquery version "3.1";

declare variable $xml := doc("har.xml");

<Results>
  <?xml-stylesheet type="text/xsl" href="../results_style.xsl"?>

  <!-- 1. All Activities -->
  <AllActivities>
  {
    for $a in $xml/Activities/Activity
    return $a
  }
  </AllActivities>

  <!-- 2. Activities with confidence > 0.9 -->
  <HighConfidenceActivities>
  {
    for $a in $xml/Activities/Activity[Prediction/@confidence > 0.9]
    return $a
  }
  </HighConfidenceActivities>

  <!-- 3. Accelerometer readings -->
  <AccelerometerReadings>
  {
    for $acc in $xml/Activities/Activity/SensorData/Accelerometer
    return $acc
  }
  </AccelerometerReadings>

  <!-- 4. Gyroscope readings -->
  <GyroscopeReadings>
  {
    for $g in $xml/Activities/Activity/SensorData/Gyroscope
    return $g
  }
  </GyroscopeReadings>

  <!-- 5. Activity names -->
  <ActivityNames>
  {
    for $n in $xml/Activities/Activity/Name
    return $n
  }
  </ActivityNames>

</Results>