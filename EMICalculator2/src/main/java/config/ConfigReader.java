package config;

import java.io.FileInputStream;
import java.io.IOException;
import java.util.Properties;
import org.apache.log4j.Logger;

public class ConfigReader {
    private static final Logger log = Logger.getLogger(ConfigReader.class);
    private static Properties properties = new Properties();

    // Static block: loads config.properties file once when the class is loaded
    static {
        try {
            FileInputStream fis = new FileInputStream("src/main/resources/config.properties");
            properties.load(fis);
            log.info("Config loaded from src/main/resources/config.properties");
        } catch (IOException e) {
            log.error("Failed to load config.properties", e);
        }
    }

    // Returns property value for the given key
    public static String getProperty(String key) {
        return properties.getProperty(key);
    }
}
